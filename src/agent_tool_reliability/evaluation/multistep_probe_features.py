"""Fixed-path feature materialization for the Phase 7 multi-step transfer.

The module keeps imports light.  PyArrow, Torch, Transformers, NumPy and
Safetensors are loaded only inside the numeric or artifact-verification path.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import ctypes
from dataclasses import dataclass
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
from typing import Any, Callable, Mapping, Sequence
import warnings

from agent_tool_reliability.evaluation import multistep_probe_transfer_contract as contract


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREREGISTRATION_COMMIT = "5d9ed75c75ca0409f5ca9ca5aa1d365fecdc916e"
PREREGISTRATION_TREE = "1a141d4872f40e0580044586043f453a1fe812d8"
EXECUTION_RELATIVE_PATHS = (
    "scripts/materialize_multistep_probe_features.py",
    "src/agent_tool_reliability/evaluation/multistep_probe_features.py",
    "scripts/evaluate_multistep_probe_transfer.py",
    "src/agent_tool_reliability/evaluation/multistep_probe_transfer.py",
)

ATTEMPT_NAME = "attempt.v1.json"
READY_NAME = "ready-for-score.v1.json"
SCORE_ATTEMPT_NAME = "score-attempt.v1.json"
FEATURE_REPORT_NAME = "features.v1.json"
FEATURE_TENSOR_NAME = "features.v1.safetensors"
PREFLIGHT_SCORE_NAME = "preflight-score.v1.json"
FEATURE_EVIDENCE_SCOPE = "phase7-multistep-probe-features-evidence-v1"
PREFLIGHT_EVIDENCE_SCOPE = "phase7-multistep-probe-preflight-evidence-v1"
ATTEMPT_SCOPE = "phase7-multistep-probe-feature-attempt-v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")

_FORBIDDEN_TRACKED_KEYS = {
    "answer",
    "answers",
    "completed_steps",
    "hidden_states",
    "hidden_values",
    "input_ids",
    "instruction",
    "instructions",
    "messages",
    "parameters",
    "label",
    "labels",
    "logit",
    "logits",
    "predictions",
    "probability",
    "probabilities",
    "probabilities",
    "records",
    "rendered_prompt",
    "step_results",
    "steps",
    "task_ids",
    "tool_results",
    "tools",
}


class MultiStepFeatureError(RuntimeError):
    """A fixed input, state, numeric operation, or artifact differs."""


@dataclass(frozen=True, slots=True)
class FeaturePaths:
    project_root: Path
    source_test: Path
    preflight_candidate: Path
    preflight_final: Path
    preflight_evidence: Path
    feature_candidate: Path
    feature_final: Path
    feature_evidence: Path

    @classmethod
    def production(cls) -> "FeaturePaths":
        root = PROJECT_ROOT
        return cls(
            project_root=root,
            source_test=root / contract.SOURCE_TEST_RELATIVE_PATH,
            preflight_candidate=root / contract.PREFLIGHT_CANDIDATE_RELATIVE_PATH,
            preflight_final=root / contract.PREFLIGHT_FINAL_RELATIVE_PATH,
            preflight_evidence=root / contract.PREFLIGHT_EVIDENCE_RELATIVE_PATH,
            feature_candidate=root / contract.FEATURE_CANDIDATE_RELATIVE_PATH,
            feature_final=root / contract.FEATURE_FINAL_RELATIVE_PATH,
            feature_evidence=root / contract.FEATURE_EVIDENCE_RELATIVE_PATH,
        )

    @classmethod
    def synthetic(cls, project_root: Path) -> "FeaturePaths":
        root = project_root.resolve()
        return cls(
            project_root=root,
            source_test=root / "inputs/test.parquet",
            preflight_candidate=root / "local/.preflight.candidate",
            preflight_final=root / "local/preflight",
            preflight_evidence=root / "tracked/preflight.json",
            feature_candidate=root / "local/.features.candidate",
            feature_final=root / "local/features",
            feature_evidence=root / "tracked/features.json",
        )


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    current_commit: str
    current_tree: str
    files: Mapping[str, Mapping[str, Any]]
    files_sha256: str

    def value(self) -> dict[str, Any]:
        return {
            "current_commit": self.current_commit,
            "current_tree": self.current_tree,
            "files": {key: dict(value) for key, value in self.files.items()},
            "files_sha256": self.files_sha256,
            "preregistration_commit": PREREGISTRATION_COMMIT,
            "preregistration_tree": PREREGISTRATION_TREE,
        }


@dataclass(frozen=True, slots=True)
class StateSpec:
    task_id: int
    step_index: int
    environment: str
    difficulty: str
    source_semantic_sha256: str
    state_semantic_sha256: str
    user_content_sha256: str

    def key(self) -> tuple[int, int]:
        return self.task_id, self.step_index

    def value(self) -> dict[str, Any]:
        return {
            "difficulty": self.difficulty,
            "environment": self.environment,
            "source_semantic_sha256": self.source_semantic_sha256,
            "state_semantic_sha256": self.state_semantic_sha256,
            "step_index": self.step_index,
            "task_id": self.task_id,
            "user_content_sha256": self.user_content_sha256,
        }


@dataclass(frozen=True, slots=True)
class PreparedState:
    spec: StateSpec
    source_task: Any
    user_content: str


@dataclass(frozen=True, slots=True)
class FeatureOperationResult:
    hidden_states: Any
    task_ids: Any
    step_indices: Any
    input_token_counts: Any
    layer_indices: Any
    forward_seconds: Any
    records: tuple[Mapping[str, Any], ...]
    batch_runtime: tuple[Mapping[str, Any], ...]


@dataclass(frozen=True, slots=True)
class FeatureTransactionSummary:
    action: str
    state_count: int
    feature_forward_performed: bool
    awaiting_probe_score: bool
    evidence_sha256: str | None


def canonical_json_bytes(value: Any) -> bytes:
    return contract.canonical_json_bytes(value)


def pretty_json_bytes(value: Any) -> bytes:
    return contract.pretty_json_bytes(value)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return contract.sha256_file(path)


def semantic_sha256(value: Mapping[str, Any]) -> str:
    return contract.semantic_sha256(value)


def with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["semantic_sha256"] = semantic_sha256(result)
    return result


def _git(root: Path, *args: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if check and result.returncode != 0:
        raise MultiStepFeatureError(f"git command failed: {' '.join(args)}")
    return result.stdout.strip()


def _git_is_ancestor(root: Path, older: str, newer: str) -> bool:
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", older, newer],
        cwd=root,
        check=False,
        capture_output=True,
    )
    return result.returncode == 0


def _capture_file(root: Path, relative_path: str) -> dict[str, Any]:
    path = root / relative_path
    _require_regular(path, relative_path)
    return {
        "file_sha256": sha256_file(path),
        "relative_path": relative_path,
        "size_bytes": path.stat().st_size,
    }


def capture_execution_context(*, require_clean: bool = True) -> ExecutionContext:
    contract.load_and_validate_contract()
    current_commit = _git(PROJECT_ROOT, "rev-parse", "HEAD")
    current_tree = _git(PROJECT_ROOT, "rev-parse", "HEAD^{tree}")
    if not _git_is_ancestor(PROJECT_ROOT, PREREGISTRATION_COMMIT, current_commit):
        raise MultiStepFeatureError("runner commit is not a preregistration descendant")
    if _git(PROJECT_ROOT, "rev-parse", f"{PREREGISTRATION_COMMIT}^{{tree}}") != PREREGISTRATION_TREE:
        raise MultiStepFeatureError("preregistration tree differs")
    for relative_path in EXECUTION_RELATIVE_PATHS:
        probe = subprocess.run(
            ["git", "cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative_path}"],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
        )
        if probe.returncode == 0:
            raise MultiStepFeatureError("runner existed before preregistration")
        tracked = subprocess.run(
            ["git", "cat-file", "-e", f"HEAD:{relative_path}"],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
        )
        if tracked.returncode != 0:
            raise MultiStepFeatureError("runner source is not committed")
    status = _git(PROJECT_ROOT, "status", "--porcelain=v1", "--untracked-files=all")
    if require_clean and status:
        raise MultiStepFeatureError("production runner requires a clean worktree")
    files = {path: _capture_file(PROJECT_ROOT, path) for path in EXECUTION_RELATIVE_PATHS}
    digest = sha256_bytes(canonical_json_bytes(files))
    return ExecutionContext(current_commit, current_tree, files, digest)


def assert_execution_context_current(
    context: ExecutionContext, *, allow_expected_evidence: Path | None = None
) -> None:
    current_commit = _git(PROJECT_ROOT, "rev-parse", "HEAD")
    if current_commit != context.current_commit:
        raise MultiStepFeatureError("execution commit changed")
    current_files = {
        path: _capture_file(PROJECT_ROOT, path) for path in EXECUTION_RELATIVE_PATHS
    }
    if canonical_json_bytes(current_files) != canonical_json_bytes(context.files):
        raise MultiStepFeatureError("execution source changed")
    status_lines = [
        line for line in _git(PROJECT_ROOT, "status", "--porcelain=v1", "--untracked-files=all").splitlines() if line
    ]
    if allow_expected_evidence is None:
        if status_lines:
            raise MultiStepFeatureError("worktree changed during execution")
    else:
        expected = allow_expected_evidence.relative_to(PROJECT_ROOT).as_posix()
        if status_lines not in ([f"?? {expected}"], [f" A {expected}"]):
            raise MultiStepFeatureError("unexpected worktree change after evidence")


def _assert_paths(paths: FeaturePaths, *, production: bool) -> None:
    resolved_root = paths.project_root.resolve()
    if production:
        expected = FeaturePaths.production()
        if paths != expected:
            raise MultiStepFeatureError("production path override is forbidden")
    else:
        project = PROJECT_ROOT.resolve()
        if resolved_root == project or resolved_root in project.parents or project in resolved_root.parents:
            raise MultiStepFeatureError("synthetic root overlaps repository")
    values = [
        paths.preflight_candidate,
        paths.preflight_final,
        paths.preflight_evidence,
        paths.feature_candidate,
        paths.feature_final,
        paths.feature_evidence,
    ]
    if len({path.absolute() for path in values}) != len(values):
        raise MultiStepFeatureError("artifact paths collide")
    for path in values:
        try:
            path.absolute().relative_to(paths.project_root.absolute())
        except ValueError as error:
            raise MultiStepFeatureError("artifact path escapes root") from error
        _reject_symlink_components(path, allow_missing=True)


def _reject_symlink_components(path: Path, *, allow_missing: bool) -> None:
    current = Path(path.anchor)
    for part in path.absolute().parts[1:]:
        current = current / part
        try:
            mode = os.lstat(current).st_mode
        except FileNotFoundError:
            if allow_missing:
                continue
            raise MultiStepFeatureError(f"required path missing: {path}")
        if stat.S_ISLNK(mode):
            raise MultiStepFeatureError(f"symlink component rejected: {current}")


def _require_regular(path: Path, label: str) -> None:
    _reject_symlink_components(path, allow_missing=False)
    try:
        mode = os.lstat(path).st_mode
    except FileNotFoundError as error:
        raise MultiStepFeatureError(f"{label} is missing") from error
    if not stat.S_ISREG(mode):
        raise MultiStepFeatureError(f"{label} is not a regular file")


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_exclusive(path: Path, payload: bytes) -> None:
    _reject_symlink_components(path.parent, allow_missing=False)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=False) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        os.close(descriptor)
    _fsync_directory(path.parent)


def _link_no_clobber(candidate: Path, final: Path) -> None:
    _require_regular(candidate, "evidence candidate")
    final.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink_components(final.parent, allow_missing=False)
    try:
        os.link(candidate, final)
    except FileExistsError as error:
        raise MultiStepFeatureError("competing evidence bytes are preserved") from error
    _fsync_directory(final.parent)
    candidate.unlink()
    _fsync_directory(candidate.parent)


def _rename_directory_no_replace(candidate: Path, final: Path) -> None:
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        function = libc.renamex_np
        function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        function.restype = ctypes.c_int
        if function(os.fsencode(candidate), os.fsencode(final), 0x00000004) != 0:
            number = ctypes.get_errno()
            if number == errno.EEXIST or final.exists() or final.is_symlink():
                raise MultiStepFeatureError("competing final directory won race")
            raise MultiStepFeatureError(
                f"exclusive feature directory rename failed: errno={number}"
            )
    else:  # pragma: no cover - the frozen production runtime is Darwin.
        if final.exists() or final.is_symlink():
            raise MultiStepFeatureError("competing final directory is preserved")
        os.rename(candidate, final)
    _fsync_directory(final.parent)


def _load_json(path: Path, label: str) -> dict[str, Any]:
    _require_regular(path, label)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise MultiStepFeatureError(f"invalid {label}") from error
    if type(value) is not dict:
        raise MultiStepFeatureError(f"{label} must be an object")
    return value


def _walk_raw_free(value: Any) -> None:
    if type(value) is dict:
        overlap = set(value) & _FORBIDDEN_TRACKED_KEYS
        if overlap:
            raise MultiStepFeatureError(f"tracked evidence contains raw keys: {sorted(overlap)}")
        for item in value.values():
            _walk_raw_free(item)
    elif type(value) is list:
        for item in value:
            _walk_raw_free(item)
    elif type(value) is float and not math.isfinite(value):
        raise MultiStepFeatureError("tracked evidence contains non-finite value")


def verify_production_inputs() -> dict[str, Any]:
    value = contract.load_and_validate_contract()
    contract.verify_fixed_references()
    contract.verify_code_references()
    contract.capture_single_hop_latency_inventory()
    paths = FeaturePaths.production()
    _assert_paths(paths, production=True)
    _require_regular(paths.source_test, "multi-hop test shard")
    if sha256_file(paths.source_test) != contract.EXPECTED_FIXED_REFERENCES["multi_hop_test_parquet"]["file_sha256"]:
        raise MultiStepFeatureError("multi-hop test shard changed")
    return {
        "contract_sha256": sha256_file(PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH),
        "contract_semantic_sha256": value["semantic_sha256"],
        "source_test_sha256": sha256_file(paths.source_test),
    }


def _source_task_hash(task: Any) -> str:
    return sha256_bytes(canonical_json_bytes(task.to_json_value()))


def load_production_test_tasks() -> tuple[Any, ...]:
    from agent_tool_reliability.datasets.when2tool import decode_row, validate_arrow_schema
    import pyarrow.parquet as parquet

    paths = FeaturePaths.production()
    table = parquet.read_table(paths.source_test)
    validate_arrow_schema(table.schema)
    if table.num_rows != 450 or any(table.column(name).null_count for name in table.column_names):
        raise MultiStepFeatureError("multi-hop test table shape differs")
    tasks = tuple(decode_row(row, row_index=index) for index, row in enumerate(table.to_pylist()))
    ids = [task.id for task in tasks]
    if len(ids) != 450 or len(set(ids)) != 450:
        raise MultiStepFeatureError("multi-hop test task identity differs")
    expected_tools = {
        "CalculatorEnv": ("evaluate_expression", "get_last_result", "clear_last_result"),
        "CodeExecutorEnv": ("run_code",),
        "RetrieverEnv": ("search_corpus", "read_doc"),
    }
    groups: Counter[tuple[str, str]] = Counter()
    for task in tasks:
        if task.env_name not in expected_tools or task.difficulty not in contract.DIFFICULTY_ORDER:
            raise MultiStepFeatureError("multi-hop environment or difficulty differs")
        if task.multi_step is not True or task.tools != expected_tools[task.env_name]:
            raise MultiStepFeatureError("multi-hop tool task differs")
        if len(task.steps) != 3 or not all(type(item) is str and item for item in task.steps):
            raise MultiStepFeatureError("multi-hop steps differ")
        if task.answer != task.steps[-1]:
            raise MultiStepFeatureError("multi-hop final answer differs from final step")
        groups[(task.env_name, task.difficulty)] += 1
    if groups != Counter({(environment, difficulty): 50 for environment in contract.ENVIRONMENT_ORDER for difficulty in contract.DIFFICULTY_ORDER}):
        raise MultiStepFeatureError("multi-hop group counts differ")
    return tasks


def build_state_user_content(task: Any, step_index: int) -> str:
    if type(step_index) is not int or step_index not in contract.STEP_ORDER:
        raise MultiStepFeatureError("step index differs")
    if step_index == 1:
        return task.instruction
    state = {
        "completed_steps": [
            {"result": task.steps[index - 1], "step": index}
            for index in range(1, step_index)
        ],
        "next_step": step_index,
        "total_steps": 3,
    }
    return (
        task.instruction
        + "\n\n"
        + contract.STATE_SUFFIX_HEADING
        + "\n"
        + canonical_json_bytes(state).decode("utf-8")
        + "\n"
        + contract.STATE_SUFFIX_TRAILER
    )


def prepare_states(tasks: Sequence[Any], *, preflight: bool) -> tuple[PreparedState, ...]:
    selected = tuple(tasks)
    if preflight:
        by_id = {task.id: task for task in tasks}
        if set(contract.PREFLIGHT_TASK_IDS) - set(by_id):
            raise MultiStepFeatureError("preflight task IDs are missing")
        selected = tuple(by_id[task_id] for task_id in contract.PREFLIGHT_TASK_IDS)
    result: list[PreparedState] = []
    for task in selected:
        source_hash = _source_task_hash(task)
        for step_index in contract.STEP_ORDER:
            user_content = build_state_user_content(task, step_index)
            value = {
                "difficulty": task.difficulty,
                "environment": task.env_name,
                "source_semantic_sha256": source_hash,
                "step_index": step_index,
                "task_id": task.id,
                "user_content_sha256": sha256_bytes(user_content.encode("utf-8")),
            }
            state_hash = sha256_bytes(canonical_json_bytes(value))
            spec = StateSpec(
                task_id=task.id,
                step_index=step_index,
                environment=task.env_name,
                difficulty=task.difficulty,
                source_semantic_sha256=source_hash,
                state_semantic_sha256=state_hash,
                user_content_sha256=value["user_content_sha256"],
            )
            result.append(PreparedState(spec, task, user_content))
    expected = 27 if preflight else 1350
    if len(result) != expected or len({item.spec.key() for item in result}) != expected:
        raise MultiStepFeatureError("prepared state inventory differs")
    return tuple(result)


def _state_batches(states: Sequence[PreparedState], *, preflight: bool) -> tuple[tuple[PreparedState, ...], ...]:
    if preflight:
        return (tuple(states),)
    groups: dict[tuple[str, str, int], list[PreparedState]] = defaultdict(list)
    for item in states:
        groups[(item.spec.environment, item.spec.difficulty, item.spec.step_index)].append(item)
    batches: list[tuple[PreparedState, ...]] = []
    for environment in contract.ENVIRONMENT_ORDER:
        for difficulty in contract.DIFFICULTY_ORDER:
            for step_index in contract.STEP_ORDER:
                group = groups[(environment, difficulty, step_index)]
                if len(group) != 50:
                    raise MultiStepFeatureError("full feature group count differs")
                for start in range(0, 50, 20):
                    batches.append(tuple(group[start : start + 20]))
    if len(batches) != 81:
        raise MultiStepFeatureError("feature shard count differs")
    return tuple(batches)


def _surrogate_batch(batch: Sequence[PreparedState]) -> tuple[tuple[Any, ...], dict[int, PreparedState]]:
    from agent_tool_reliability.datasets.when2tool import When2ToolTask
    from agent_tool_reliability.evaluation import probe_materialization_protocol as protocol

    counters: defaultdict[tuple[str, str], int] = defaultdict(int)
    tasks: list[Any] = []
    state_by_id: dict[int, PreparedState] = {}
    for item in batch:
        key = (item.spec.environment, item.spec.difficulty)
        counters[key] += 1
        ordinal = counters[key]
        if ordinal > 20:
            raise MultiStepFeatureError("surrogate batch exceeds train ID grammar")
        transient_id = (
            protocol.ENVIRONMENT_ID_INDEX[item.spec.environment] * 10_000
            + protocol.DIFFICULTY_ID_CODE[item.spec.difficulty] * 1_000
            + ordinal
        )
        source = item.source_task
        surrogate = When2ToolTask(
            id=transient_id,
            difficulty=item.spec.difficulty,
            multi_step=False,
            instruction=item.user_content,
            env_name=item.spec.environment,
            tools=tuple(source.tools),
            parameters=dict(source.parameters),
            answer=source.answer,
            steps=(),
            tags=protocol.ENVIRONMENT_TAGS[item.spec.environment],
        )
        protocol.validate_materialization_task(surrogate)
        tasks.append(surrogate)
        state_by_id[transient_id] = item
    if len(state_by_id) != len(batch):
        raise MultiStepFeatureError("surrogate IDs collide")
    return tuple(tasks), state_by_id


def _production_model_context() -> tuple[Any, Any, Any]:
    from agent_tool_reliability.models.provenance import (
        assert_model_manifest_matches,
        build_model_manifest,
        download_verified_model,
    )
    from agent_tool_reliability.models.qwen3 import load_verified_tokenizer
    from agent_tool_reliability.utils.runtime import RuntimeSelection, collect_runtime_diagnostics

    verified = download_verified_model(PROJECT_ROOT / "data/cache/huggingface/hub", offline=True)
    assert_model_manifest_matches(
        PROJECT_ROOT / "models/manifests/qwen3_1_7b.v1.json",
        build_model_manifest(verified),
    )
    selection = collect_runtime_diagnostics().selection
    if selection != RuntimeSelection(device="mps", dtype="float16", reason="mps_available"):
        raise MultiStepFeatureError("multi-step feature extraction requires MPS/FP16")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") not in (None, "", "0"):
        raise MultiStepFeatureError("MPS fallback must be disabled")
    return verified, load_verified_tokenizer(verified), selection


@contextmanager
def _fixed_feature_system_policy() -> Any:
    """Temporarily bind the anchored Phase 1-G renderer to this contract.

    The tokenizer/extractor implementation is frozen and intentionally reused,
    while Phase 7 preregistered a slightly more explicit neutral system
    message.  Both list and tensor tokenization read this module global, so the
    scoped binding makes their independent replays identical and restores the
    predecessor value even after an exception.
    """

    from agent_tool_reliability.evaluation import probe_materialization_protocol as protocol

    previous = protocol.FEATURE_SYSTEM_POLICY
    protocol.FEATURE_SYSTEM_POLICY = contract.FEATURE_SYSTEM_POLICY
    try:
        yield
    finally:
        protocol.FEATURE_SYSTEM_POLICY = previous


def run_production_feature_operation(states: Sequence[PreparedState], *, preflight: bool) -> FeatureOperationResult:
    import numpy as np
    import torch
    from agent_tool_reliability.datasets.when2tool import task_sha256
    from agent_tool_reliability.models.qwen3_probe_materialization import (
        run_qwen_probe_hidden_extraction,
        tokenize_probe_feature_inputs,
    )

    ordered_states = tuple(states)
    batches = _state_batches(ordered_states, preflight=preflight)
    hidden_parts: list[Any] = []
    records_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    runtime: list[dict[str, Any]] = []
    for batch_index, batch in enumerate(batches, start=1):
        surrogate_tasks, state_by_id = _surrogate_batch(batch)
        verified, tokenizer, selection = _production_model_context()
        with _fixed_feature_system_policy():
            tokenization = tokenize_probe_feature_inputs(tokenizer, surrogate_tasks)
            run = run_qwen_probe_hidden_extraction(
                verified=verified,
                tokenizer=tokenizer,
                tasks=surrogate_tasks,
                source_semantic_hashes={task.id: task_sha256(task) for task in surrogate_tasks},
                tokenization=tokenization,
                selection=selection,
            )
        ids = [int(value) for value in run.task_ids.tolist()]
        if ids != [item.task_id for item in tokenization.selected]:
            raise MultiStepFeatureError("feature run transient order differs")
        hidden_parts.append(run.hidden_states)
        selected_by_id = {item.task_id: item for item in tokenization.selected}
        observations = {item.task_id: item for item in run.observations}
        task_runtime = {item.task_id: item for item in run.task_runtime}
        for transient_id in ids:
            prepared = state_by_id[transient_id]
            token = selected_by_id[transient_id]
            observation = observations[transient_id]
            elapsed = task_runtime[transient_id].elapsed_seconds
            key = prepared.spec.key()
            records_by_key[key] = {
                **prepared.spec.value(),
                "all_finite": observation.all_finite,
                "any_nonzero": observation.any_nonzero,
                "feature_values_sha256": observation.feature_values_sha256,
                "input_ids_sha256": token.input_ids_sha256,
                "input_token_count": token.token_count,
                "last_token_id": token.last_token_id,
                "last_token_index": token.last_token_index,
                "forward_seconds": elapsed,
            }
        runtime.append(
            {
                "batch_index": batch_index,
                "state_count": len(batch),
                "model": run.model_runtime.to_dict(),
            }
        )
        tokenizer = None
        verified = None
    if set(records_by_key) != {item.spec.key() for item in ordered_states}:
        raise MultiStepFeatureError("feature records do not cover states")
    # Concatenated run order follows transient IDs within each batch, not the
    # canonical source-task/step order. Rebuild using row hashes and an index.
    concatenated = torch.cat(hidden_parts, dim=0).contiguous()
    run_keys: list[tuple[int, int]] = []
    for batch in batches:
        _, state_by_id = _surrogate_batch(batch)
        run_keys.extend(state_by_id[key].spec.key() for key in sorted(state_by_id))
    row_by_key = {key: concatenated[index] for index, key in enumerate(run_keys)}
    hidden = torch.stack([row_by_key[item.spec.key()] for item in ordered_states], dim=0).contiguous()
    task_ids = torch.tensor([item.spec.task_id for item in ordered_states], dtype=torch.int64)
    steps = torch.tensor([item.spec.step_index for item in ordered_states], dtype=torch.int64)
    counts = torch.tensor(
        [records_by_key[item.spec.key()]["input_token_count"] for item in ordered_states],
        dtype=torch.int64,
    )
    seconds = torch.tensor(
        [records_by_key[item.spec.key()]["forward_seconds"] for item in ordered_states],
        dtype=torch.float64,
    )
    records = tuple(records_by_key[item.spec.key()] for item in ordered_states)
    if tuple(hidden.shape) != (len(ordered_states), 29, 2048) or hidden.dtype != torch.float32:
        raise MultiStepFeatureError("feature tensor shape or dtype differs")
    if not bool(torch.isfinite(hidden).all().item()) or any(not record["any_nonzero"] for record in records):
        raise MultiStepFeatureError("feature tensor contains invalid rows")
    if int(counts.max().item()) > 2048:
        raise MultiStepFeatureError("feature input token cap exceeded")
    return FeatureOperationResult(
        hidden_states=hidden,
        task_ids=task_ids,
        step_indices=steps,
        input_token_counts=counts,
        layer_indices=torch.arange(29, dtype=torch.int64),
        forward_seconds=seconds,
        records=records,
        batch_runtime=tuple(runtime),
    )


def _result_tensor_bytes(result: FeatureOperationResult) -> bytes:
    from safetensors.torch import save

    return save(
        {
            "forward_seconds": result.forward_seconds.contiguous(),
            "hidden_states": result.hidden_states.contiguous(),
            "input_token_counts": result.input_token_counts.contiguous(),
            "layer_indices": result.layer_indices.contiguous(),
            "step_indices": result.step_indices.contiguous(),
            "task_ids": result.task_ids.contiguous(),
        }
    )


def _aggregate_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups: Counter[tuple[str, str, int]] = Counter()
    for item in records:
        groups[(item["environment"], item["difficulty"], item["step_index"])] += 1
    return {
        "all_finite": all(item["all_finite"] is True for item in records),
        "all_rows_nonzero": all(item["any_nonzero"] is True for item in records),
        "group_counts": [
            {
                "count": groups[(environment, difficulty, step)],
                "difficulty": difficulty,
                "environment": environment,
                "step_index": step,
            }
            for environment in contract.ENVIRONMENT_ORDER
            for difficulty in contract.DIFFICULTY_ORDER
            for step in contract.STEP_ORDER
        ],
        "maximum_input_tokens": max(item["input_token_count"] for item in records),
        "minimum_input_tokens": min(item["input_token_count"] for item in records),
        "state_count": len(records),
    }


def build_feature_report(
    *,
    stage: str,
    execution: Mapping[str, Any],
    result: FeatureOperationResult,
    tensor_reference: Mapping[str, Any],
) -> dict[str, Any]:
    if stage not in {"preflight", "features"}:
        raise MultiStepFeatureError("feature stage differs")
    return with_semantic(
        {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "contract": {
                "file_sha256": sha256_file(PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH),
                "relative_path": contract.CONTRACT_RELATIVE_PATH,
            },
            "execution": dict(execution),
            "feature_tensor": dict(tensor_reference),
            "records": [dict(item) for item in result.records],
            "runtime": {"batches": [dict(item) for item in result.batch_runtime]},
            "scope": f"phase7-multistep-probe-{stage}-features-v1",
            "stage": stage,
            "status": "complete",
            "summary": _aggregate_records(result.records),
        }
    )


def _attempt_value(*, stage: str, execution: Mapping[str, Any], state_count: int) -> dict[str, Any]:
    return with_semantic(
        {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "attempt_number": 1,
            "contract_sha256": sha256_file(PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH),
            "execution": dict(execution),
            "scope": ATTEMPT_SCOPE,
            "stage": stage,
            "state_count": state_count,
            "status": "feature-forward-boundary-armed",
        }
    )


def _begin_candidate(candidate: Path, marker: Mapping[str, Any]) -> None:
    if candidate.exists() or candidate.is_symlink():
        raise MultiStepFeatureError("feature candidate/orphan blocks retry")
    candidate.parent.mkdir(parents=True, exist_ok=True)
    os.mkdir(candidate)
    _fsync_directory(candidate.parent)
    _write_exclusive(candidate / ATTEMPT_NAME, pretty_json_bytes(marker))


def _file_reference(path: Path, root: Path, *, semantic: str | None = None) -> dict[str, Any]:
    try:
        relative = path.absolute().relative_to(root.absolute()).as_posix()
    except ValueError as error:
        raise MultiStepFeatureError("file reference escapes artifact root") from error
    value = {
        "file_sha256": sha256_file(path),
        "relative_path": relative,
        "size_bytes": path.stat().st_size,
    }
    if semantic is not None:
        value["semantic_sha256"] = semantic
    return value


def _file_reference_for_publish(
    source: Path,
    published_path: Path,
    root: Path,
    *,
    semantic: str | None = None,
) -> dict[str, Any]:
    """Bind current immutable bytes to their eventual fixed public path."""

    try:
        relative = published_path.absolute().relative_to(root.absolute()).as_posix()
    except ValueError as error:
        raise MultiStepFeatureError("published file reference escapes artifact root") from error
    value = {
        "file_sha256": sha256_file(source),
        "relative_path": relative,
        "size_bytes": source.stat().st_size,
    }
    if semantic is not None:
        value["semantic_sha256"] = semantic
    return value


def _validate_feature_report_envelope(value: Mapping[str, Any], *, stage: str, state_count: int) -> None:
    expected = {
        "artifact_namespace",
        "contract",
        "execution",
        "feature_tensor",
        "records",
        "runtime",
        "scope",
        "semantic_sha256",
        "stage",
        "status",
        "summary",
    }
    if type(value) is not dict or set(value) != expected:
        raise MultiStepFeatureError("feature report schema differs")
    if (
        value["semantic_sha256"] != semantic_sha256(value)
        or value["artifact_namespace"] != contract.ARTIFACT_NAMESPACE
        or value["scope"] != f"phase7-multistep-probe-{stage}-features-v1"
        or value["stage"] != stage
        or value["status"] != "complete"
    ):
        raise MultiStepFeatureError("feature report envelope differs")
    records = value["records"]
    if type(records) is not list or len(records) != state_count:
        raise MultiStepFeatureError("feature report record count differs")
    keys = {
        "all_finite",
        "any_nonzero",
        "difficulty",
        "environment",
        "feature_values_sha256",
        "forward_seconds",
        "input_ids_sha256",
        "input_token_count",
        "last_token_id",
        "last_token_index",
        "source_semantic_sha256",
        "state_semantic_sha256",
        "step_index",
        "task_id",
        "user_content_sha256",
    }
    seen: set[tuple[int, int]] = set()
    for item in records:
        if type(item) is not dict or set(item) != keys:
            raise MultiStepFeatureError("feature report row schema differs")
        if type(item["task_id"]) is not int or type(item["step_index"]) is not int or item["step_index"] not in contract.STEP_ORDER:
            raise MultiStepFeatureError("feature row identity type differs")
        if type(item["input_token_count"]) is not int or not 1 <= item["input_token_count"] <= 2048:
            raise MultiStepFeatureError("feature row token count differs")
        if type(item["forward_seconds"]) is not float or not math.isfinite(item["forward_seconds"]) or item["forward_seconds"] < 0:
            raise MultiStepFeatureError("feature row timing differs")
        if item["all_finite"] is not True or item["any_nonzero"] is not True:
            raise MultiStepFeatureError("feature row finite/nonzero status differs")
        for name in ("feature_values_sha256", "input_ids_sha256", "source_semantic_sha256", "state_semantic_sha256", "user_content_sha256"):
            if type(item[name]) is not str or _SHA256.fullmatch(item[name]) is None:
                raise MultiStepFeatureError("feature row digest differs")
        key = (item["task_id"], item["step_index"])
        if key in seen:
            raise MultiStepFeatureError("feature row identity duplicates")
        seen.add(key)
    if value["summary"] != _aggregate_records(records):
        raise MultiStepFeatureError("feature report summary differs")


def verify_feature_bundle(
    directory: Path,
    *,
    stage: str,
    state_count: int,
    allow_attempt: bool,
    require_ready: bool,
    require_score: bool = False,
    reference_root: Path | None = None,
    published_directory: Path | None = None,
) -> dict[str, Any]:
    if directory.is_symlink() or not directory.is_dir():
        raise MultiStepFeatureError("feature bundle directory differs")
    expected = {FEATURE_REPORT_NAME, FEATURE_TENSOR_NAME}
    if allow_attempt:
        expected.add(ATTEMPT_NAME)
    if require_ready:
        expected.add(READY_NAME)
    if require_score:
        expected.add(PREFLIGHT_SCORE_NAME)
    if (directory / SCORE_ATTEMPT_NAME).exists():
        expected.add(SCORE_ATTEMPT_NAME)
    inventory = {path.name for path in directory.iterdir()}
    if inventory != expected:
        raise MultiStepFeatureError("feature bundle inventory differs")
    report = _load_json(directory / FEATURE_REPORT_NAME, "feature report")
    _validate_feature_report_envelope(report, stage=stage, state_count=state_count)
    tensor_path = directory / FEATURE_TENSOR_NAME
    _require_regular(tensor_path, "feature tensor")
    reference = report["feature_tensor"]
    root = PROJECT_ROOT if reference_root is None else reference_root
    published = directory if published_directory is None else published_directory
    if type(reference) is not dict or canonical_json_bytes(reference) != canonical_json_bytes(
        _file_reference_for_publish(
            tensor_path, published / FEATURE_TENSOR_NAME, root
        )
    ):
        raise MultiStepFeatureError("feature tensor reference differs")
    from safetensors.numpy import load_file
    import numpy as np

    arrays = load_file(tensor_path)
    if set(arrays) != {"forward_seconds", "hidden_states", "input_token_counts", "layer_indices", "step_indices", "task_ids"}:
        raise MultiStepFeatureError("feature tensor inventory differs")
    expected_shapes = {
        "forward_seconds": (state_count,),
        "hidden_states": (state_count, 29, 2048),
        "input_token_counts": (state_count,),
        "layer_indices": (29,),
        "step_indices": (state_count,),
        "task_ids": (state_count,),
    }
    if any(tuple(arrays[name].shape) != shape for name, shape in expected_shapes.items()):
        raise MultiStepFeatureError("feature tensor shapes differ")
    if arrays["hidden_states"].dtype != np.float32 or arrays["forward_seconds"].dtype != np.float64:
        raise MultiStepFeatureError("feature tensor float dtypes differ")
    if any(arrays[name].dtype != np.int64 for name in ("input_token_counts", "layer_indices", "step_indices", "task_ids")):
        raise MultiStepFeatureError("feature tensor integer dtypes differ")
    if not np.isfinite(arrays["hidden_states"]).all() or not np.isfinite(arrays["forward_seconds"]).all():
        raise MultiStepFeatureError("feature tensor contains non-finite values")
    if not np.array_equal(arrays["layer_indices"], np.arange(29, dtype=np.int64)):
        raise MultiStepFeatureError("feature layer indices differ")
    if not np.array_equal(arrays["step_indices"], np.tile(np.arange(1, 4, dtype=np.int64), state_count // 3)):
        raise MultiStepFeatureError("feature step order differs")
    if not np.array_equal(arrays["task_ids"][0::3], arrays["task_ids"][1::3]) or not np.array_equal(
        arrays["task_ids"][1::3], arrays["task_ids"][2::3]
    ):
        raise MultiStepFeatureError("feature task triplets differ")
    if len(set(int(value) for value in arrays["task_ids"][0::3])) != state_count // 3:
        raise MultiStepFeatureError("feature task identities duplicate")
    report_keys = [(item["task_id"], item["step_index"]) for item in report["records"]]
    tensor_keys = list(zip(arrays["task_ids"].tolist(), arrays["step_indices"].tolist(), strict=True))
    if report_keys != tensor_keys:
        raise MultiStepFeatureError("feature tensor/report identity differs")
    for index, item in enumerate(report["records"]):
        row = np.ascontiguousarray(arrays["hidden_states"][index])
        if not np.any(row) or sha256_bytes(row.tobytes(order="C")) != item["feature_values_sha256"]:
            raise MultiStepFeatureError("feature row hash differs")
    return report


def _feature_evidence(
    *,
    stage: str,
    execution: Mapping[str, Any],
    report_path: Path,
    tensor_path: Path,
    report: Mapping[str, Any],
    reference_root: Path,
) -> dict[str, Any]:
    scope = PREFLIGHT_EVIDENCE_SCOPE if stage == "preflight" else FEATURE_EVIDENCE_SCOPE
    summary = report["summary"]
    value = with_semantic(
        {
            "artifact_namespace": contract.ARTIFACT_NAMESPACE,
            "boundaries": {
                "fit_refit_or_selection_performed": False,
                "generation_or_tool_execution_performed": False,
                "multi_hop_feature_forward_performed": True,
                "multi_hop_metric_evaluation_performed": False,
                "network_performed": False,
                "raw_per_state_values_tracked": False,
            },
            "contract_sha256": sha256_file(PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH),
            "execution": dict(execution),
            "feature_report": _file_reference(
                report_path, reference_root, semantic=report["semantic_sha256"]
            ),
            "feature_tensor": _file_reference(tensor_path, reference_root),
            "scope": scope,
            "stage": stage,
            "status": "complete" if stage == "features" else "awaiting-probe-score",
            "summary": {
                "all_finite": summary["all_finite"],
                "all_rows_nonzero": summary["all_rows_nonzero"],
                "maximum_input_tokens": summary["maximum_input_tokens"],
                "state_count": summary["state_count"],
            },
        }
    )
    _walk_raw_free(value)
    return value


def _write_evidence(path: Path, value: Mapping[str, Any]) -> None:
    payload = pretty_json_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.parent / f".{path.name}.{os.getpid()}.candidate"
    _write_exclusive(candidate, payload)
    _link_no_clobber(candidate, path)


def _write_feature_payload(
    *,
    candidate: Path,
    stage: str,
    execution: Mapping[str, Any],
    result: FeatureOperationResult,
    reference_root: Path,
    published_directory: Path,
) -> dict[str, Any]:
    tensor_path = candidate / FEATURE_TENSOR_NAME
    _write_exclusive(tensor_path, _result_tensor_bytes(result))
    tensor_ref = _file_reference_for_publish(
        tensor_path,
        published_directory / FEATURE_TENSOR_NAME,
        reference_root,
    )
    report = build_feature_report(stage=stage, execution=execution, result=result, tensor_reference=tensor_ref)
    _write_exclusive(candidate / FEATURE_REPORT_NAME, pretty_json_bytes(report))
    _fsync_directory(candidate)
    return report


def _candidate_marker(candidate: Path, expected: Mapping[str, Any]) -> None:
    value = _load_json(candidate / ATTEMPT_NAME, "feature attempt marker")
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise MultiStepFeatureError("feature attempt marker differs")


def _finish_full_features(
    *,
    paths: FeaturePaths,
    candidate: Path,
    final: Path,
    evidence_path: Path,
    marker: Mapping[str, Any],
    execution: Mapping[str, Any],
    state_count: int,
) -> FeatureTransactionSummary:
    report = verify_feature_bundle(
        candidate,
        stage="features",
        state_count=state_count,
        allow_attempt=True,
        require_ready=False,
        reference_root=paths.project_root,
        published_directory=final,
    )
    _candidate_marker(candidate, marker)
    marker_path = candidate / ATTEMPT_NAME
    marker_path.unlink()
    _fsync_directory(candidate)
    _rename_directory_no_replace(candidate, final)
    report_path = final / FEATURE_REPORT_NAME
    tensor_path = final / FEATURE_TENSOR_NAME
    evidence = _feature_evidence(
        stage="features",
        execution=execution,
        report_path=report_path,
        tensor_path=tensor_path,
        report=report,
        reference_root=paths.project_root,
    )
    _write_evidence(evidence_path, evidence)
    return FeatureTransactionSummary(
        "run", state_count, True, False, sha256_file(evidence_path)
    )


def run_feature_transaction(
    *,
    paths: FeaturePaths,
    stage: str,
    execution: ExecutionContext | Mapping[str, Any],
    states: Sequence[PreparedState],
    operation: Callable[[Sequence[PreparedState]], FeatureOperationResult],
    production: bool,
) -> FeatureTransactionSummary:
    if stage not in {"preflight", "features"}:
        raise MultiStepFeatureError("feature transaction stage differs")
    _assert_paths(paths, production=production)
    if production:
        if not isinstance(execution, ExecutionContext):
            raise MultiStepFeatureError("production execution context authorization differs")
        assert_execution_context_current(execution)
    execution_value = execution.value() if isinstance(execution, ExecutionContext) else dict(execution)
    candidate = paths.preflight_candidate if stage == "preflight" else paths.feature_candidate
    final = paths.preflight_final if stage == "preflight" else paths.feature_final
    evidence = paths.preflight_evidence if stage == "preflight" else paths.feature_evidence
    state_count = 27 if stage == "preflight" else 1350
    if len(states) != state_count:
        raise MultiStepFeatureError("feature transaction state count differs")
    if candidate.exists() or candidate.is_symlink():
        if stage == "preflight" and candidate.is_dir() and {
            path.name for path in candidate.iterdir()
        } == {ATTEMPT_NAME, FEATURE_REPORT_NAME, FEATURE_TENSOR_NAME, READY_NAME}:
            verify_feature_bundle(
                candidate,
                stage="preflight",
                state_count=27,
                allow_attempt=True,
                require_ready=True,
                reference_root=paths.project_root,
                published_directory=final,
            )
            return FeatureTransactionSummary("awaiting-score", 27, False, True, None)
        raise MultiStepFeatureError("feature candidate/orphan blocks retry")
    if final.exists() or final.is_symlink() or evidence.exists() or evidence.is_symlink():
        if stage == "features" and final.is_dir() and evidence.is_file():
            verify_feature_bundle(
                final,
                stage="features",
                state_count=1350,
                allow_attempt=False,
                require_ready=False,
                reference_root=paths.project_root,
            )
            return FeatureTransactionSummary("skip", 1350, False, False, sha256_file(evidence))
        raise MultiStepFeatureError("existing feature output state differs")
    marker = _attempt_value(stage=stage, execution=execution_value, state_count=state_count)
    _begin_candidate(candidate, marker)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = operation(states)
        if production:
            assert_execution_context_current(execution)
        _write_feature_payload(
            candidate=candidate,
            stage=stage,
            execution=execution_value,
            result=result,
            reference_root=paths.project_root,
            published_directory=final,
        )
        _candidate_marker(candidate, marker)
        if stage == "preflight":
            ready = with_semantic(
                {
                    "scope": "phase7-multistep-probe-preflight-ready-v1",
                    "state_count": 27,
                    "status": "awaiting-probe-score",
                }
            )
            _write_exclusive(candidate / READY_NAME, pretty_json_bytes(ready))
            verify_feature_bundle(
                candidate,
                stage="preflight",
                state_count=27,
                allow_attempt=True,
                require_ready=True,
                reference_root=paths.project_root,
                published_directory=final,
            )
            if production:
                assert_execution_context_current(execution)
            return FeatureTransactionSummary("prepared", 27, True, True, None)
        summary = _finish_full_features(
            paths=paths,
            candidate=candidate,
            final=final,
            evidence_path=evidence,
            marker=marker,
            execution=execution_value,
            state_count=state_count,
        )
        if production:
            assert_execution_context_current(execution, allow_expected_evidence=evidence)
        return summary
    except Warning as warning:
        raise MultiStepFeatureError(
            f"feature operation emitted fatal {type(warning).__name__}"
        ) from warning


def production_prepare_preflight(execution: ExecutionContext) -> FeatureTransactionSummary:
    verify_production_inputs()
    states = prepare_states(load_production_test_tasks(), preflight=True)
    return run_feature_transaction(
        paths=FeaturePaths.production(),
        stage="preflight",
        execution=execution,
        states=states,
        operation=lambda items: run_production_feature_operation(items, preflight=True),
        production=True,
    )


def production_materialize_features(execution: ExecutionContext) -> FeatureTransactionSummary:
    paths = FeaturePaths.production()
    from agent_tool_reliability.evaluation import multistep_probe_transfer as transfer

    transfer.verify_completed_preflight(
        transfer.EvaluationPaths.production(), current_execution=execution
    )
    states = prepare_states(load_production_test_tasks(), preflight=False)
    return run_feature_transaction(
        paths=paths,
        stage="features",
        execution=execution,
        states=states,
        operation=lambda items: run_production_feature_operation(items, preflight=False),
        production=True,
    )


def verify_prepared_preflight(paths: FeaturePaths) -> dict[str, Any]:
    _assert_paths(paths, production=paths == FeaturePaths.production())
    if paths.preflight_final.exists() or paths.preflight_final.is_symlink() or paths.preflight_evidence.exists() or paths.preflight_evidence.is_symlink():
        raise MultiStepFeatureError("prepared preflight already has final output")
    candidate = paths.preflight_candidate
    if candidate.is_symlink() or not candidate.is_dir():
        raise MultiStepFeatureError("prepared preflight candidate is absent")
    return verify_feature_bundle(
        candidate,
        stage="preflight",
        state_count=27,
        allow_attempt=True,
        require_ready=True,
        reference_root=paths.project_root,
        published_directory=paths.preflight_final,
    )


def verify_completed_preflight(paths: FeaturePaths, *, structural: bool) -> dict[str, Any]:
    _assert_paths(paths, production=paths == FeaturePaths.production())
    if paths.preflight_candidate.exists() or paths.preflight_candidate.is_symlink():
        raise MultiStepFeatureError("preflight candidate/orphan blocks completion")
    report = verify_feature_bundle(
        paths.preflight_final,
        stage="preflight",
        state_count=27,
        allow_attempt=False,
        require_ready=False,
        require_score=True,
        reference_root=paths.project_root,
    )
    evidence = _load_json(paths.preflight_evidence, "preflight evidence")
    if evidence.get("semantic_sha256") != semantic_sha256(evidence):
        raise MultiStepFeatureError("preflight evidence semantic hash differs")
    if evidence.get("scope") != PREFLIGHT_EVIDENCE_SCOPE or evidence.get("status") != "complete":
        raise MultiStepFeatureError("preflight evidence status differs")
    _walk_raw_free(evidence)
    if evidence.get("feature_report", {}).get("file_sha256") != sha256_file(paths.preflight_final / FEATURE_REPORT_NAME):
        raise MultiStepFeatureError("preflight evidence/report binding differs")
    if evidence.get("preflight_score", {}).get("file_sha256") != sha256_file(paths.preflight_final / PREFLIGHT_SCORE_NAME):
        raise MultiStepFeatureError("preflight evidence/score binding differs")
    return {"report": report, "evidence": evidence}


def verify_completed_features(paths: FeaturePaths) -> dict[str, Any]:
    _assert_paths(paths, production=paths == FeaturePaths.production())
    if paths.feature_candidate.exists() or paths.feature_candidate.is_symlink():
        raise MultiStepFeatureError("feature candidate/orphan blocks verification")
    report = verify_feature_bundle(
        paths.feature_final,
        stage="features",
        state_count=1350,
        allow_attempt=False,
        require_ready=False,
        reference_root=paths.project_root,
    )
    evidence = _load_json(paths.feature_evidence, "feature evidence")
    expected = _feature_evidence(
        stage="features",
        execution=report["execution"],
        report_path=paths.feature_final / FEATURE_REPORT_NAME,
        tensor_path=paths.feature_final / FEATURE_TENSOR_NAME,
        report=report,
        reference_root=paths.project_root,
    )
    if canonical_json_bytes(evidence) != canonical_json_bytes(expected):
        raise MultiStepFeatureError("feature evidence differs")
    return {"report": report, "evidence": evidence}
