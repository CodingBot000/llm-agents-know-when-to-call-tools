"""Run the preregistered Phase 9 ToolFailBench 959-row holdout.

The production surface is deliberately fixed.  Materialization is split into
20 domain-by-failure-mode shards.  Every shard arms a durable marker before
its first row-level model operation; completed shards are immutable and an
incomplete candidate is preserved as a terminal, manual-inspection state.
Evaluation is a separate, no-fit transaction that is available only after the
raw-free materialization manifest has been committed at the current Git HEAD.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence
import warnings

from agent_tool_reliability.evaluation import (
    toolfailbench_risk_aware_holdout_contract as holdout_contract,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_FILE_SHA256 = (
    "686e5846467f4c250e2697a2192f1c1e666dbdca71a49cbd5a145a6a3e839992"
)
CONTRACT_SEMANTIC_SHA256 = (
    "fbd83282a997d3729c1d9387ee733fb4f5681021af6236a817cbff1b1795d675"
)
PREREGISTRATION_COMMIT = "d28324a77287381d4073b1911d058c6d601f2c91"
PREREGISTRATION_TREE = "c1034432a2d888b48fdd47586ca4696fc15fae2d"
RUNNER_RELATIVE_PATHS = holdout_contract.PLANNED_RUNNER_RELATIVE_PATHS
INHERITED_RUNNER_RELATIVE_PATH = (
    "src/agent_tool_reliability/agent/toolfailbench_routing_pilot.py"
)
INHERITED_RUNNER_SHA256 = (
    "c48197227d128c79f3826fb6e6482259df1abb379b06534dfc8452b32cbc51cc"
)

EXPECTED_ROWS = holdout_contract.EXPECTED_HOLDOUT_ROWS
EXPECTED_LAYERS = 29
EXPECTED_HIDDEN = 2_048
MATERIALIZATION_SCOPE = f"{holdout_contract.SCOPE}-materialization"
MATERIALIZATION_EVIDENCE_SCOPE = f"{MATERIALIZATION_SCOPE}-evidence"
EVALUATION_SCOPE = f"{holdout_contract.SCOPE}-evaluation"
EVALUATION_EVIDENCE_SCOPE = f"{EVALUATION_SCOPE}-evidence"
SHARD_MARKER_NAME = "attempt.v1.json"
SHARD_REPORT_NAME = "materialization.v1.json"
SHARD_TENSOR_NAME = "features.v1.safetensors"
SHARD_EVIDENCE_SUFFIX = ".evidence.v1.json"
EVALUATION_MARKER_NAME = "attempt.v1.json"
EVALUATION_REPORT_NAME = "result.v1.json"
SHARD_MARKER_STATUS = "risk-aware-holdout-shard-boundary-armed"
EVALUATION_MARKER_STATUS = "risk-aware-holdout-evaluation-boundary-armed"

_SHA256 = re.compile(r"[0-9a-f]{64}")
_GIT_HASH = re.compile(r"[0-9a-f]{40}")
_FIXED_ENVIRONMENT = {
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "17",
    "VECLIB_MAXIMUM_THREADS": "1",
}
_FORBIDDEN_TRACKED_KEYS = frozenset(
    {
        "answer", "answers", "arguments", "coefficient", "coefficients",
        "decoded_output", "feature_values", "generated_text", "hidden_states",
        "hidden_values", "input_ids", "instruction", "instructions", "intercept",
        "intercepts", "label", "labels", "logit", "logits", "messages",
        "observations", "parameters", "prediction", "predictions", "probabilities",
        "prompt", "prompts", "raw_output", "record", "records", "row", "rows",
        "scaler_mean", "scaler_scale", "task_id", "task_ids", "token_ids",
        "tool_payload", "tools", "trace", "user_message",
    }
)


class ToolFailBenchRiskAwareHoldoutError(RuntimeError):
    """A fixed input, runtime, state, or artifact differs."""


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
    rows: tuple[Any, ...]
    tokenizer: Any
    verified_model: Any
    tokenization: Mapping[str, tuple[Any, ...]]
    runtime: Mapping[str, Any]
    execution: Mapping[str, Any]
    dataset_fingerprint: str
    tokenization_fingerprint: str
    _authorization: object


@dataclass(frozen=True, slots=True)
class ShardPaths:
    root: Path
    slug: str
    candidate: Path
    final: Path
    evidence: Path

    @classmethod
    def production(cls, slug: str) -> "ShardPaths":
        if slug not in shard_slugs():
            raise ToolFailBenchRiskAwareHoldoutError("unknown materialization shard")
        root = PROJECT_ROOT / holdout_contract.MATERIALIZATION_ROOT_RELATIVE_PATH
        return cls(
            root=PROJECT_ROOT,
            slug=slug,
            candidate=root / f".{slug}.candidate",
            final=root / slug,
            evidence=root / f"{slug}{SHARD_EVIDENCE_SUFFIX}",
        )

    @classmethod
    def fixture(cls, root: Path, slug: str = "fixture__control") -> "ShardPaths":
        resolved = _fixture_root(root)
        base = resolved / "materialization"
        return cls(
            root=resolved,
            slug=slug,
            candidate=base / f".{slug}.candidate",
            final=base / slug,
            evidence=base / f"{slug}{SHARD_EVIDENCE_SUFFIX}",
        )

    @property
    def marker(self) -> Path:
        return self.candidate / SHARD_MARKER_NAME

    @property
    def candidate_report(self) -> Path:
        return self.candidate / SHARD_REPORT_NAME

    @property
    def candidate_tensor(self) -> Path:
        return self.candidate / SHARD_TENSOR_NAME

    @property
    def final_report(self) -> Path:
        return self.final / SHARD_REPORT_NAME

    @property
    def final_tensor(self) -> Path:
        return self.final / SHARD_TENSOR_NAME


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
            candidate=PROJECT_ROOT / holdout_contract.EVALUATION_CANDIDATE_RELATIVE_PATH,
            final=PROJECT_ROOT / holdout_contract.EVALUATION_FINAL_RELATIVE_PATH,
            evidence=PROJECT_ROOT / holdout_contract.EVALUATION_EVIDENCE_RELATIVE_PATH,
        )

    @classmethod
    def fixture(cls, root: Path) -> "EvaluationPaths":
        resolved = _fixture_root(root)
        return cls(
            root=resolved,
            candidate=resolved / "local/.evaluation.candidate",
            final=resolved / "local/evaluation.v1",
            evidence=resolved / "manifest/evaluation.v1.json",
        )

    @property
    def marker(self) -> Path:
        return self.candidate / EVALUATION_MARKER_NAME

    @property
    def candidate_report(self) -> Path:
        return self.candidate / EVALUATION_REPORT_NAME

    @property
    def final_report(self) -> Path:
        return self.final / EVALUATION_REPORT_NAME


@dataclass(frozen=True, slots=True)
class TransactionSummary:
    action: str
    row_count: int
    completed_shards: int
    model_loaded: bool
    generation_performed: bool
    feature_forward_performed: bool
    prediction_replay_performed: bool
    metric_computed: bool
    tool_execution_performed: bool
    evidence_file_sha256: str | None
    evidence_semantic_sha256: str | None


def _original() -> Any:
    from agent_tool_reliability.agent import toolfailbench_routing_pilot

    return toolfailbench_routing_pilot


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _pretty(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _semantic(value: Mapping[str, Any]) -> str:
    return _sha256_bytes(
        _canonical({key: child for key, child in value.items() if key != "semantic_sha256"})
    )


def _with_semantic(value: dict[str, Any]) -> dict[str, Any]:
    value["semantic_sha256"] = _semantic(value)
    return value


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ToolFailBenchRiskAwareHoldoutError(
            f"{label} is unreadable: {type(error).__name__}"
        ) from None
    if type(value) is not dict:
        raise ToolFailBenchRiskAwareHoldoutError(f"{label} is not an object")
    return value


def _q12(value: float) -> str:
    if not math.isfinite(value):
        raise ToolFailBenchRiskAwareHoldoutError("metric is non-finite")
    return format(
        Decimal(str(value)).quantize(Decimal("0.000000000001"), rounding=ROUND_HALF_EVEN),
        "f",
    )


def _fatal_warning(label: str, operation: Callable[[], Any]) -> Any:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return operation()
    except Warning as warning:
        raise ToolFailBenchRiskAwareHoldoutError(
            f"{label} emitted fatal {type(warning).__name__}: {warning}"
        ) from warning


def _fixture_root(root: Path) -> Path:
    resolved = root.resolve()
    project = PROJECT_ROOT.resolve()
    if resolved == project or project in resolved.parents or resolved in project.parents:
        raise ToolFailBenchRiskAwareHoldoutError("fixture root overlaps project root")
    return resolved


def _assert_no_symlink(path: Path, *, root: Path, allow_missing: bool) -> None:
    original = _original()
    try:
        original._assert_no_symlink(path, root=root, allow_missing=allow_missing)
    except original.ToolFailBenchRoutingPilotError as error:
        raise ToolFailBenchRiskAwareHoldoutError(str(error)) from None


def _run_git(*arguments: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=PROJECT_ROOT, capture_output=True, text=True,
        check=False,
    )
    if check and result.returncode != 0:
        raise ToolFailBenchRiskAwareHoldoutError(f"git {' '.join(arguments)} failed")
    return result.stdout.strip()


def _is_ancestor(ancestor: str, descendant: str) -> bool:
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode not in {0, 1}:
        raise ToolFailBenchRiskAwareHoldoutError("git ancestry check failed")
    return result.returncode == 0


def _runner_files() -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for relative in RUNNER_RELATIVE_PATHS:
        path = PROJECT_ROOT / relative
        _assert_no_symlink(path, root=PROJECT_ROOT, allow_missing=False)
        if not path.is_file():
            raise ToolFailBenchRiskAwareHoldoutError(f"runner file differs: {relative}")
        payload = path.read_bytes()
        result[relative] = {
            "file_sha256": _sha256_bytes(payload),
            "size_bytes": len(payload),
        }
    return result


def _capture_execution(*, require_clean: bool) -> dict[str, Any]:
    commit = _run_git("rev-parse", "HEAD")
    tree = _run_git("rev-parse", "HEAD^{tree}")
    if (
        not _is_ancestor(PREREGISTRATION_COMMIT, commit)
        or _run_git("show", "-s", "--format=%T", PREREGISTRATION_COMMIT)
        != PREREGISTRATION_TREE
    ):
        raise ToolFailBenchRiskAwareHoldoutError("preregistration provenance differs")
    if require_clean and _run_git("status", "--porcelain", "--untracked-files=all"):
        raise ToolFailBenchRiskAwareHoldoutError("production execution requires a clean worktree")
    files = _runner_files()
    for relative in files:
        if _run_git("ls-files", "--error-unmatch", relative, check=False) != relative:
            raise ToolFailBenchRiskAwareHoldoutError(f"runner is untracked: {relative}")
        committed = subprocess.run(
            ["git", "show", f"HEAD:{relative}"], cwd=PROJECT_ROOT,
            capture_output=True, check=False,
        )
        if committed.returncode != 0 or committed.stdout != (PROJECT_ROOT / relative).read_bytes():
            raise ToolFailBenchRiskAwareHoldoutError(f"runner differs from HEAD: {relative}")
        if subprocess.run(
            ["git", "cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative}"],
            cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            check=False,
        ).returncode == 0:
            raise ToolFailBenchRiskAwareHoldoutError("runner existed before preregistration")
    return {
        "execution_commit": commit,
        "execution_tree": tree,
        "files": files,
        "files_sha256": _sha256_bytes(_canonical(files)),
        "preregistration_commit": PREREGISTRATION_COMMIT,
        "preregistration_tree": PREREGISTRATION_TREE,
        "tracked_worktree_clean_before_attempt": True,
    }


def _validate_stored_execution(value: Any) -> dict[str, Any]:
    keys = {
        "execution_commit", "execution_tree", "files", "files_sha256",
        "preregistration_commit", "preregistration_tree",
        "tracked_worktree_clean_before_attempt",
    }
    current = _run_git("rev-parse", "HEAD")
    if (
        type(value) is not dict
        or set(value) != keys
        or type(value.get("execution_commit")) is not str
        or _GIT_HASH.fullmatch(value["execution_commit"]) is None
        or type(value.get("execution_tree")) is not str
        or _GIT_HASH.fullmatch(value["execution_tree"]) is None
        or value.get("preregistration_commit") != PREREGISTRATION_COMMIT
        or value.get("preregistration_tree") != PREREGISTRATION_TREE
        or value.get("tracked_worktree_clean_before_attempt") is not True
        or not _is_ancestor(PREREGISTRATION_COMMIT, value["execution_commit"])
        or not _is_ancestor(value["execution_commit"], current)
        or _run_git("show", "-s", "--format=%T", value["execution_commit"])
        != value["execution_tree"]
    ):
        raise ToolFailBenchRiskAwareHoldoutError("stored execution provenance differs")
    files = value["files"]
    if type(files) is not dict or set(files) != set(RUNNER_RELATIVE_PATHS):
        raise ToolFailBenchRiskAwareHoldoutError("stored runner inventory differs")
    for relative, reference in files.items():
        committed = subprocess.run(
            ["git", "show", f"{value['execution_commit']}:{relative}"],
            cwd=PROJECT_ROOT, capture_output=True, check=False,
        )
        if (
            committed.returncode != 0
            or type(reference) is not dict
            or set(reference) != {"file_sha256", "size_bytes"}
            or type(reference["file_sha256"]) is not str
            or _SHA256.fullmatch(reference["file_sha256"]) is None
            or type(reference["size_bytes"]) is not int
            or reference["size_bytes"] <= 0
            or reference["file_sha256"] != _sha256_bytes(committed.stdout)
            or reference["size_bytes"] != len(committed.stdout)
            or (PROJECT_ROOT / relative).read_bytes() != committed.stdout
        ):
            raise ToolFailBenchRiskAwareHoldoutError(f"stored runner differs: {relative}")
    if value["files_sha256"] != _sha256_bytes(_canonical(files)):
        raise ToolFailBenchRiskAwareHoldoutError("stored runner aggregate differs")
    return dict(value)


def _verify_contract_and_inherited_runner() -> dict[str, Any]:
    path = PROJECT_ROOT / holdout_contract.CONTRACT_RELATIVE_PATH
    _assert_no_symlink(path, root=PROJECT_ROOT, allow_missing=False)
    if (
        not path.is_file()
        or _sha256_file(path) != CONTRACT_FILE_SHA256
        or _load_json(path, "risk-aware contract").get("semantic_sha256")
        != CONTRACT_SEMANTIC_SHA256
    ):
        raise ToolFailBenchRiskAwareHoldoutError("risk-aware contract differs")
    inherited = PROJECT_ROOT / INHERITED_RUNNER_RELATIVE_PATH
    _assert_no_symlink(inherited, root=PROJECT_ROOT, allow_missing=False)
    if not inherited.is_file() or _sha256_file(inherited) != INHERITED_RUNNER_SHA256:
        raise ToolFailBenchRiskAwareHoldoutError("inherited Phase 8 runner differs")
    try:
        summary = holdout_contract.verify_contract_file()
    except holdout_contract.ToolFailBenchRiskAwareHoldoutContractError as error:
        raise ToolFailBenchRiskAwareHoldoutError(str(error)) from None
    return summary


def shard_slugs() -> tuple[str, ...]:
    return tuple(
        f"{domain}__{mode}"
        for domain in holdout_contract.DOMAINS
        for mode in holdout_contract.FAILURE_MODES
    )


def _shard_parts(slug: str) -> tuple[str, str]:
    if slug not in shard_slugs():
        raise ToolFailBenchRiskAwareHoldoutError("unknown shard slug")
    domain, mode = slug.split("__", 1)
    return domain, mode


def _load_holdout_rows() -> tuple[Any, ...]:
    original = _original()
    source = original.toolfailbench_source
    source.verify_manifest(source.SourcePaths.production(), source.SourcePolicy.production())
    index = _load_json(original.SOURCE_INDEX, "ToolFailBench source index")
    source.validate_index(index, policy=source.SourcePolicy.production())
    records = index["records"]
    pilot_ids = set(holdout_contract.pilot_contract._selected_ids_for_scan())
    excluded = set(holdout_contract.source_contract.PRIOR_EXPOSED_TASK_IDS)
    selected_records = [
        item for item in records
        if item["task_id"] not in pilot_ids and item["task_id"] not in excluded
    ]
    selected_ids = {item["task_id"] for item in selected_records}
    record_by_id = {item["task_id"]: item for item in selected_records}
    selected: list[Any] = []
    observed: set[str] = set()
    for domain in source.contract.DOMAINS:
        tasks_path = original.SOURCE_ROOT / f"tasks_v5/{domain}/tasks.json"
        tools_path = original.SOURCE_ROOT / f"tasks_v5/{domain}/tools.json"
        prompt_path = original.SOURCE_ROOT / f"system_prompts/v5/{domain}.md"
        for path in (tasks_path, tools_path, prompt_path):
            _assert_no_symlink(path, root=PROJECT_ROOT, allow_missing=False)
        tasks = _load_json(tasks_path, f"{domain} tasks").get("tasks")
        tools = original._sorted_tools(_load_json(tools_path, f"{domain} tools").get("tools"))
        system_prompt = original._strip_frontmatter(prompt_path.read_text(encoding="utf-8"))
        if type(tasks) is not list or len(tasks) != 200 or len(tools) != 9:
            raise ToolFailBenchRiskAwareHoldoutError("domain source population differs")
        for task in tasks:
            if type(task) is not dict or task.get("task_id") not in selected_ids:
                continue
            task_id = task["task_id"]
            record = record_by_id[task_id]
            if (
                task.get("domain") != domain
                or task.get("turn_type") != "single"
                or task.get("target_failure_mode") != record["target_failure_mode"]
                or type(task.get("user_message")) is not str
                or not task["user_message"]
                or original._sha256_bytes(original.canonical_json_bytes(task))
                != record["task_semantic_sha256"]
            ):
                raise ToolFailBenchRiskAwareHoldoutError("holdout source task differs")
            selected.append(
                original.PilotRow(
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
            observed.add(task_id)
    selected.sort(key=lambda item: item.source_order)
    if observed != selected_ids or len(selected) != EXPECTED_ROWS:
        raise ToolFailBenchRiskAwareHoldoutError("holdout source rows are incomplete")
    if (
        _sha256_bytes(_canonical([item.task_id for item in selected]))
        != holdout_contract.HOLDOUT_IDS_SHA256
        or _sha256_bytes(_canonical(selected_records))
        != holdout_contract.HOLDOUT_RECORDS_SHA256
    ):
        raise ToolFailBenchRiskAwareHoldoutError("holdout row digest differs")
    return tuple(selected)


def _dataset_fingerprint(rows: Sequence[Any]) -> str:
    return _sha256_bytes(_canonical([item.anchor_value() for item in rows]))


def _tokenize_inputs(tokenizer: Any, rows: Sequence[Any]) -> dict[str, tuple[Any, ...]]:
    original = _original()
    result: dict[str, tuple[Any, ...]] = {}
    for variant in ("default_agent", "probe_router", "prompt_router"):
        values: list[Any] = []
        for row in rows:
            messages, tools = original._messages(row, variant)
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
                raise ToolFailBenchRiskAwareHoldoutError(
                    f"{variant} tokenization failed: {type(error).__name__}"
                ) from None
            input_ids, _ = original._list_tokenizer_output(encoded)
            values.append(
                original.TokenInput(
                    task_id=row.task_id,
                    input_token_count=len(input_ids),
                    input_ids_sha256=_sha256_bytes(_canonical(input_ids)),
                )
            )
        result[variant] = tuple(values)
    return result


def _tokenization_fingerprint(value: Mapping[str, Sequence[Any]]) -> str:
    return _sha256_bytes(
        _canonical(
            {
                name: [asdict(item) for item in items]
                for name, items in sorted(value.items())
            }
        )
    )


def verify_materialization_context(*, require_clean: bool = True) -> MaterializationContext:
    _verify_contract_and_inherited_runner()
    execution = _capture_execution(require_clean=require_clean)
    original = _original()
    try:
        runtime = original._root_runtime_identity()
        verified, tokenizer = original._verify_model_and_tokenizer()
    except original.ToolFailBenchRoutingPilotError as error:
        raise ToolFailBenchRiskAwareHoldoutError(str(error)) from None
    rows = _load_holdout_rows()
    tokenization = _tokenize_inputs(tokenizer, rows)
    dataset = _dataset_fingerprint(rows)
    tokenized = _tokenization_fingerprint(tokenization)
    authorization = _ProductionAuthorization(
        rows_object_id=id(rows),
        tokenizer_object_id=id(tokenizer),
        verified_model_object_id=id(verified),
        dataset_fingerprint=dataset,
        tokenization_fingerprint=tokenized,
        execution_files_sha256=execution["files_sha256"],
    )
    return MaterializationContext(
        rows=rows,
        tokenizer=tokenizer,
        verified_model=verified,
        tokenization=tokenization,
        runtime=runtime,
        execution=execution,
        dataset_fingerprint=dataset,
        tokenization_fingerprint=tokenized,
        _authorization=authorization,
    )


def _assert_context_unchanged(context: MaterializationContext) -> None:
    authorization = context._authorization
    if (
        type(authorization) is not _ProductionAuthorization
        or id(context.rows) != authorization.rows_object_id
        or id(context.tokenizer) != authorization.tokenizer_object_id
        or id(context.verified_model) != authorization.verified_model_object_id
        or _dataset_fingerprint(context.rows) != authorization.dataset_fingerprint
        or context.dataset_fingerprint != authorization.dataset_fingerprint
        or _tokenization_fingerprint(context.tokenization)
        != authorization.tokenization_fingerprint
        or context.tokenization_fingerprint != authorization.tokenization_fingerprint
        or context.execution.get("files_sha256") != authorization.execution_files_sha256
        or _runner_files() != context.execution.get("files")
    ):
        raise ToolFailBenchRiskAwareHoldoutError("materialization context changed")
    _verify_contract_and_inherited_runner()


def _rows_for_shard(rows: Sequence[Any], slug: str) -> tuple[Any, ...]:
    domain, mode = _shard_parts(slug)
    selected = tuple(
        row for row in rows
        if row.domain == domain and row.target_failure_mode == mode
    )
    expected = holdout_contract.EXPECTED_CELL_COUNTS[f"{domain}|{mode}"]
    if len(selected) != expected:
        raise ToolFailBenchRiskAwareHoldoutError("shard row count differs")
    return selected


def _shard_context(context: MaterializationContext, slug: str) -> MaterializationContext:
    rows = _rows_for_shard(context.rows, slug)
    ids = {row.task_id for row in rows}
    tokenization = {
        name: tuple(item for item in items if item.task_id in ids)
        for name, items in context.tokenization.items()
    }
    dataset = _dataset_fingerprint(rows)
    tokenized = _tokenization_fingerprint(tokenization)
    authorization = _ProductionAuthorization(
        rows_object_id=id(rows),
        tokenizer_object_id=id(context.tokenizer),
        verified_model_object_id=id(context.verified_model),
        dataset_fingerprint=dataset,
        tokenization_fingerprint=tokenized,
        execution_files_sha256=context.execution["files_sha256"],
    )
    return MaterializationContext(
        rows=rows,
        tokenizer=context.tokenizer,
        verified_model=context.verified_model,
        tokenization=tokenization,
        runtime=context.runtime,
        execution=context.execution,
        dataset_fingerprint=dataset,
        tokenization_fingerprint=tokenized,
        _authorization=authorization,
    )


def _atomic_call(name: str, *args: Any, **kwargs: Any) -> Any:
    original = _original()
    try:
        return getattr(original, name)(*args, **kwargs)
    except original.ToolFailBenchRoutingPilotError as error:
        raise ToolFailBenchRiskAwareHoldoutError(str(error)) from None


def _file_reference(path: Path, *, root: Path, relative_path: str | None = None) -> dict[str, Any]:
    _assert_no_symlink(path, root=root, allow_missing=False)
    if not path.is_file():
        raise ToolFailBenchRiskAwareHoldoutError("artifact is not a regular file")
    return {
        "file_sha256": _sha256_file(path),
        "relative_path": relative_path or path.relative_to(root).as_posix(),
        "size_bytes": path.stat().st_size,
    }


def _evidence_orphans(path: Path) -> tuple[Path, ...]:
    if not path.parent.exists():
        return ()
    return tuple(sorted(path.parent.glob(f".{path.name}.*.candidate")))


def inspect_shard_state(paths: ShardPaths) -> str:
    for path in (paths.candidate, paths.final, paths.evidence):
        _assert_no_symlink(path, root=paths.root, allow_missing=True)
    if _evidence_orphans(paths.evidence):
        raise ToolFailBenchRiskAwareHoldoutError(
            f"orphan shard evidence candidate blocks progress: {paths.slug}"
        )
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise ToolFailBenchRiskAwareHoldoutError(
            f"shard candidate requires inspection; retry forbidden: {paths.slug}"
        )
    final = paths.final.exists()
    evidence = paths.evidence.exists()
    if evidence and not final:
        raise ToolFailBenchRiskAwareHoldoutError("shard evidence exists without final")
    if not final:
        return "start"
    if not paths.final.is_dir() or {item.name for item in paths.final.iterdir()} != {
        SHARD_REPORT_NAME, SHARD_TENSOR_NAME,
    }:
        raise ToolFailBenchRiskAwareHoldoutError("shard final inventory differs")
    return "skip" if evidence else "finalize_evidence"


def _validate_materialization_root_inventory() -> None:
    root = PROJECT_ROOT / holdout_contract.MATERIALIZATION_ROOT_RELATIVE_PATH
    _assert_no_symlink(root, root=PROJECT_ROOT, allow_missing=True)
    if not root.exists():
        return
    if not root.is_dir():
        raise ToolFailBenchRiskAwareHoldoutError("materialization root is not a directory")
    allowed = {
        name
        for slug in shard_slugs()
        for name in (slug, f".{slug}.candidate", f"{slug}{SHARD_EVIDENCE_SUFFIX}")
    }
    unexpected = sorted(item.name for item in root.iterdir() if item.name not in allowed)
    if unexpected:
        raise ToolFailBenchRiskAwareHoldoutError(
            f"unexpected materialization root inventory: {unexpected}"
        )


def _tokenization_summary(items: Sequence[Any]) -> dict[str, Any]:
    counts = [item.input_token_count for item in items]
    return {
        "max_tokens": max(counts),
        "min_tokens": min(counts),
        "row_count": len(items),
        "row_hashes_sha256": _sha256_bytes(
            _canonical([item.input_ids_sha256 for item in items])
        ),
        "total_tokens": sum(counts),
    }


def _shard_marker_value(
    context: MaterializationContext, *, slug: str, full_dataset_fingerprint: str,
) -> dict[str, Any]:
    domain, mode = _shard_parts(slug)
    return _with_semantic(
        {
            "attempt_number": 1,
            "boundaries": {
                "feature_forward_performed": False,
                "generation_performed": False,
                "metric_computed": False,
                "model_row_operation_started": False,
                "probe_fit_or_refit_performed": False,
                "tool_execution_performed": False,
            },
            "contract_file_sha256": CONTRACT_FILE_SHA256,
            "execution": dict(context.execution),
            "full_holdout_dataset_fingerprint": full_dataset_fingerprint,
            "marker_version": 1,
            "row_count": len(context.rows),
            "runtime_identity": dict(context.runtime),
            "scope": MATERIALIZATION_SCOPE,
            "shard": {
                "domain": domain,
                "slug": slug,
                "target_failure_mode": mode,
            },
            "shard_dataset_fingerprint": context.dataset_fingerprint,
            "status": SHARD_MARKER_STATUS,
            "tokenization_fingerprint": context.tokenization_fingerprint,
        }
    )


def _begin_shard_attempt(
    paths: ShardPaths,
    context: MaterializationContext,
    *,
    full_dataset_fingerprint: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if paths != ShardPaths.production(paths.slug):
        raise ToolFailBenchRiskAwareHoldoutError("production shard paths differ")
    if inspect_shard_state(paths) != "start":
        raise ToolFailBenchRiskAwareHoldoutError("shard does not start from absent state")
    _atomic_call("_mkdir_exclusive", paths.candidate, root=paths.root)
    marker = _shard_marker_value(
        context, slug=paths.slug, full_dataset_fingerprint=full_dataset_fingerprint
    )
    _atomic_call("_write_exclusive", paths.marker, _pretty(marker), root=paths.root)
    return marker, _file_reference(paths.marker, root=paths.root)


def _extract_features_with_loaded_model(
    *, context: MaterializationContext, model: Any, selection: Any, torch_module: Any,
) -> tuple[Any, tuple[dict[str, Any], ...]]:
    original = _original()
    from agent_tool_reliability.models.qwen3_probe_materialization import _synchronize

    base_model = getattr(model, "model", None)
    if base_model is None or type(base_model).__name__ != original.EXPECTED_BASE_MODEL_CLASS:
        raise ToolFailBenchRiskAwareHoldoutError("base Qwen model class differs")
    expected = {item.task_id: item for item in context.tokenization["probe_router"]}
    tensor_rows: list[Any] = []
    records: list[dict[str, Any]] = []
    for row in context.rows:
        input_ids = attention_mask = outputs = None
        try:
            input_ids, attention_mask, values = original._render_tensor_input(
                tokenizer=context.tokenizer,
                row=row,
                variant="probe_router",
                expected=expected[row.task_id],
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
            hidden = getattr(outputs, "hidden_states", None)
            last = getattr(outputs, "last_hidden_state", None)
            output_keys = set(outputs.keys()) if hasattr(outputs, "keys") else set()
            expected_shape = (1, len(values), EXPECTED_HIDDEN)
            if (
                output_keys != {"last_hidden_state", "hidden_states"}
                or not isinstance(hidden, tuple)
                or len(hidden) != EXPECTED_LAYERS
                or last is None
                or any(tuple(layer.shape) != expected_shape for layer in hidden)
                or any(layer.device.type != "mps" for layer in hidden)
                or any(str(layer.dtype).removeprefix("torch.") != "float16" for layer in hidden)
                or not torch_module.equal(hidden[-1], last)
            ):
                raise ToolFailBenchRiskAwareHoldoutError("hidden-state output differs")
            selected = torch_module.stack(
                [layer[0, -1, :] for layer in hidden], dim=0
            )
            cpu = selected.to(device="cpu", dtype=torch_module.float32).contiguous()
            if (
                tuple(cpu.shape) != (EXPECTED_LAYERS, EXPECTED_HIDDEN)
                or not bool(torch_module.isfinite(cpu).all().item())
                or not bool(torch_module.count_nonzero(cpu).item())
            ):
                raise ToolFailBenchRiskAwareHoldoutError("feature row differs")
            tensor_rows.append(cpu)
            records.append(
                {
                    "all_finite": True,
                    "any_nonzero": True,
                    "elapsed_seconds": round(elapsed, 6),
                    "feature_values_sha256": _sha256_bytes(
                        cpu.numpy().tobytes(order="C")
                    ),
                    "input_ids_sha256": expected[row.task_id].input_ids_sha256,
                    "input_token_count": len(values),
                    "task_id": row.task_id,
                }
            )
        finally:
            outputs = attention_mask = input_ids = None
    tensor = torch_module.stack(tensor_rows, dim=0).contiguous()
    if tuple(tensor.shape) != (len(context.rows), EXPECTED_LAYERS, EXPECTED_HIDDEN):
        raise ToolFailBenchRiskAwareHoldoutError("feature tensor shape differs")
    return tensor, tuple(records)


def _run_shard_numeric(
    context: MaterializationContext,
    *,
    model: Any,
    selection: Any,
    model_runtime: Mapping[str, Any],
    torch_module: Any,
) -> dict[str, Any]:
    original = _original()
    try:
        default = original._generate_variant(
            context=context,
            model=model,
            selection=selection,
            variant="default_agent",
            max_new_tokens=original.DEFAULT_MAX_NEW_TOKENS,
            torch_module=torch_module,
        )
        prompt = original._generate_variant(
            context=context,
            model=model,
            selection=selection,
            variant="prompt_router",
            max_new_tokens=original.PROMPT_MAX_NEW_TOKENS,
            torch_module=torch_module,
        )
        hidden, features = _extract_features_with_loaded_model(
            context=context, model=model, selection=selection, torch_module=torch_module
        )
    except original.ToolFailBenchRoutingPilotError as error:
        raise ToolFailBenchRiskAwareHoldoutError(str(error)) from None
    from safetensors.torch import save

    tensor_bytes = save(
        {
            "hidden_states": hidden.contiguous(),
            "input_token_counts": torch_module.tensor(
                [item["input_token_count"] for item in features], dtype=torch_module.int64
            ),
            "layer_indices": torch_module.arange(EXPECTED_LAYERS, dtype=torch_module.int64),
            "source_orders": torch_module.tensor(
                [item.source_order for item in context.rows], dtype=torch_module.int64
            ),
        }
    )
    return {
        "default_observations": default,
        "feature_records": features,
        "model_runtime": dict(model_runtime),
        "prompt_observations": prompt,
        "tensor_bytes": tensor_bytes,
    }


def _observation_value(value: Any) -> dict[str, Any]:
    result = asdict(value)
    result.pop("task_id")
    return result


def _build_shard_report(
    *,
    context: MaterializationContext,
    full_dataset_fingerprint: str,
    marker_reference: Mapping[str, Any],
    operation: Mapping[str, Any],
    paths: ShardPaths,
) -> dict[str, Any]:
    default = operation["default_observations"]
    prompt = operation["prompt_observations"]
    features = operation["feature_records"]
    if (
        len(default) != len(context.rows)
        or len(prompt) != len(context.rows)
        or len(features) != len(context.rows)
        or [item.task_id for item in default] != [item.task_id for item in context.rows]
        or [item.task_id for item in prompt] != [item.task_id for item in context.rows]
        or [item["task_id"] for item in features] != [item.task_id for item in context.rows]
    ):
        raise ToolFailBenchRiskAwareHoldoutError("shard operation order differs")
    records = [
        {
            **row.anchor_value(),
            "default_agent": _observation_value(native),
            "feature": {key: child for key, child in feature.items() if key != "task_id"},
            "prompt_router": _observation_value(explicit),
        }
        for row, native, explicit, feature in zip(
            context.rows, default, prompt, features, strict=True
        )
    ]
    tensor_reference = _file_reference(
        paths.candidate_tensor,
        root=paths.root,
        relative_path=paths.final_tensor.relative_to(paths.root).as_posix(),
    )
    domain, mode = _shard_parts(paths.slug)
    return _with_semantic(
        {
            "anchors": {
                "contract_file_sha256": CONTRACT_FILE_SHA256,
                "full_holdout_dataset_fingerprint": full_dataset_fingerprint,
                "inherited_runner_file_sha256": INHERITED_RUNNER_SHA256,
                "shard_dataset_fingerprint": context.dataset_fingerprint,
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
            "execution": dict(context.execution),
            "marker_reference": dict(marker_reference),
            "materialization_version": 1,
            "model_runtime": dict(operation["model_runtime"]),
            "persistence": {
                "decoded_text_persisted": False,
                "hidden_values_persisted_in_local_tensor_only": True,
                "input_or_generated_token_arrays_persisted": False,
                "per_row_observations_tracked": False,
                "raw_task_or_tool_payload_persisted": False,
            },
            "records": records,
            "records_sha256": _sha256_bytes(_canonical(records)),
            "row_count": len(records),
            "runtime_identity": dict(context.runtime),
            "scope": MATERIALIZATION_SCOPE,
            "shard": {
                "domain": domain,
                "slug": paths.slug,
                "target_failure_mode": mode,
            },
            "status": "complete",
            "tensor": tensor_reference,
            "tokenization": {
                name: _tokenization_summary(items)
                for name, items in sorted(context.tokenization.items())
            },
        }
    )


def _validate_observation(
    value: Any, *, expected_input: Any, row: Any, prompt: bool,
) -> None:
    original = _original()
    try:
        original._validate_route_observation(
            value,
            expected_input=expected_input,
            allowed_tool_names=set() if prompt else {
                item["function"]["name"] for item in row.tools
            },
            prompt=prompt,
        )
    except original.ToolFailBenchRoutingPilotError as error:
        raise ToolFailBenchRiskAwareHoldoutError(str(error)) from None


def _validate_shard_tensor(
    path: Path, *, report: Mapping[str, Any], rows: Sequence[Any], expected_relative: str,
    root: Path = PROJECT_ROOT,
) -> None:
    import numpy as np
    from safetensors import safe_open

    _assert_no_symlink(path, root=root, allow_missing=False)
    reference = report.get("tensor")
    if (
        not path.is_file()
        or type(reference) is not dict
        or set(reference) != {"file_sha256", "relative_path", "size_bytes"}
        or reference["relative_path"] != expected_relative
        or type(reference["size_bytes"]) is not int
        or reference["size_bytes"] != path.stat().st_size
        or reference["file_sha256"] != _sha256_file(path)
    ):
        raise ToolFailBenchRiskAwareHoldoutError("shard tensor reference differs")
    with safe_open(path, framework="numpy") as handle:
        if handle.metadata() is not None or set(handle.keys()) != {
            "hidden_states", "input_token_counts", "layer_indices", "source_orders",
        }:
            raise ToolFailBenchRiskAwareHoldoutError("shard tensor inventory differs")
        hidden = handle.get_tensor("hidden_states")
        counts = handle.get_tensor("input_token_counts")
        layers = handle.get_tensor("layer_indices")
        orders = handle.get_tensor("source_orders")
    if (
        hidden.dtype != np.float32
        or hidden.shape != (len(rows), EXPECTED_LAYERS, EXPECTED_HIDDEN)
        or counts.dtype != np.int64
        or counts.shape != (len(rows),)
        or layers.dtype != np.int64
        or layers.tolist() != list(range(EXPECTED_LAYERS))
        or orders.dtype != np.int64
        or orders.tolist() != [row.source_order for row in rows]
        or not np.isfinite(hidden).all()
        or any(not np.any(hidden[index] != 0) for index in range(len(rows)))
    ):
        raise ToolFailBenchRiskAwareHoldoutError("shard tensor values differ")
    for index, record in enumerate(report["records"]):
        if (
            int(counts[index]) != record["feature"]["input_token_count"]
            or _sha256_bytes(hidden[index].tobytes(order="C"))
            != record["feature"]["feature_values_sha256"]
        ):
            raise ToolFailBenchRiskAwareHoldoutError("shard feature row differs")


def validate_shard_report(
    value: Mapping[str, Any],
    *,
    context: MaterializationContext,
    paths: ShardPaths,
    tensor_path: Path,
    full_dataset_fingerprint: str,
    expected_marker_reference: Mapping[str, Any] | None = None,
) -> None:
    keys = {
        "anchors", "boundaries", "execution", "marker_reference",
        "materialization_version", "model_runtime", "persistence", "records",
        "records_sha256", "row_count", "runtime_identity", "scope", "semantic_sha256",
        "shard", "status", "tensor", "tokenization",
    }
    domain, mode = _shard_parts(paths.slug)
    if (
        type(value) is not dict
        or set(value) != keys
        or value.get("semantic_sha256") != _semantic(value)
        or type(value.get("materialization_version")) is not int
        or value["materialization_version"] != 1
        or value.get("scope") != MATERIALIZATION_SCOPE
        or value.get("status") != "complete"
        or type(value.get("row_count")) is not int
        or value["row_count"] != len(context.rows)
        or _canonical(value.get("shard")) != _canonical({
            "domain": domain, "slug": paths.slug, "target_failure_mode": mode,
        })
        or _canonical(value.get("anchors")) != _canonical({
            "contract_file_sha256": CONTRACT_FILE_SHA256,
            "full_holdout_dataset_fingerprint": full_dataset_fingerprint,
            "inherited_runner_file_sha256": INHERITED_RUNNER_SHA256,
            "shard_dataset_fingerprint": context.dataset_fingerprint,
            "tokenization_fingerprint": context.tokenization_fingerprint,
        })
        or _canonical(value.get("runtime_identity")) != _canonical(context.runtime)
        or _canonical(value.get("boundaries")) != _canonical({
            "evaluation_metric_computed": False,
            "feature_forward_performed": True,
            "generation_performed": True,
            "model_loaded": True,
            "probe_fit_or_refit_performed": False,
            "route_predictions_observed": True,
            "tool_execution_performed": False,
        })
        or _canonical(value.get("persistence")) != _canonical({
            "decoded_text_persisted": False,
            "hidden_values_persisted_in_local_tensor_only": True,
            "input_or_generated_token_arrays_persisted": False,
            "per_row_observations_tracked": False,
            "raw_task_or_tool_payload_persisted": False,
        })
        or _canonical(value.get("tokenization")) != _canonical({
            name: _tokenization_summary(items)
            for name, items in sorted(context.tokenization.items())
        })
    ):
        raise ToolFailBenchRiskAwareHoldoutError("shard report envelope differs")
    _validate_stored_execution(value["execution"])
    marker = value["marker_reference"]
    expected_marker_path = paths.marker.relative_to(paths.root).as_posix()
    expected_marker = _with_semantic(
        {
            "attempt_number": 1,
            "boundaries": {
                "feature_forward_performed": False,
                "generation_performed": False,
                "metric_computed": False,
                "model_row_operation_started": False,
                "probe_fit_or_refit_performed": False,
                "tool_execution_performed": False,
            },
            "contract_file_sha256": CONTRACT_FILE_SHA256,
            "execution": dict(value["execution"]),
            "full_holdout_dataset_fingerprint": full_dataset_fingerprint,
            "marker_version": 1,
            "row_count": len(context.rows),
            "runtime_identity": dict(value["runtime_identity"]),
            "scope": MATERIALIZATION_SCOPE,
            "shard": {"domain": domain, "slug": paths.slug, "target_failure_mode": mode},
            "shard_dataset_fingerprint": context.dataset_fingerprint,
            "status": SHARD_MARKER_STATUS,
            "tokenization_fingerprint": context.tokenization_fingerprint,
        }
    )
    expected_marker_bytes = _pretty(expected_marker)
    if (
        type(marker) is not dict
        or set(marker) != {"file_sha256", "relative_path", "size_bytes"}
        or type(marker.get("file_sha256")) is not str
        or _SHA256.fullmatch(marker["file_sha256"]) is None
        or type(marker.get("size_bytes")) is not int
        or marker["size_bytes"] <= 0
        or marker.get("relative_path") != expected_marker_path
        or marker.get("file_sha256") != _sha256_bytes(expected_marker_bytes)
        or marker.get("size_bytes") != len(expected_marker_bytes)
        or (
            expected_marker_reference is not None
            and _canonical(marker) != _canonical(expected_marker_reference)
        )
    ):
        raise ToolFailBenchRiskAwareHoldoutError("shard marker reference differs")
    model_runtime = value["model_runtime"]
    original = _original()
    try:
        original._validate_model_runtime(model_runtime)
    except original.ToolFailBenchRoutingPilotError as error:
        raise ToolFailBenchRiskAwareHoldoutError(str(error)) from None
    if model_runtime.get("base_model_class") is not None:
        raise ToolFailBenchRiskAwareHoldoutError("shared model runtime differs")
    records = value["records"]
    if (
        type(records) is not list
        or len(records) != len(context.rows)
        or value["records_sha256"] != _sha256_bytes(_canonical(records))
    ):
        raise ToolFailBenchRiskAwareHoldoutError("shard records differ")
    default_inputs = {item.task_id: item for item in context.tokenization["default_agent"]}
    prompt_inputs = {item.task_id: item for item in context.tokenization["prompt_router"]}
    feature_inputs = {item.task_id: item for item in context.tokenization["probe_router"]}
    for row, record in zip(context.rows, records, strict=True):
        expected_keys = set(row.anchor_value()) | {
            "default_agent", "feature", "prompt_router",
        }
        if (
            type(record) is not dict
            or set(record) != expected_keys
            or _canonical({key: record[key] for key in row.anchor_value()})
            != _canonical(row.anchor_value())
        ):
            raise ToolFailBenchRiskAwareHoldoutError("shard row anchor differs")
        _validate_observation(
            record["default_agent"],
            expected_input=default_inputs[row.task_id],
            row=row,
            prompt=False,
        )
        _validate_observation(
            record["prompt_router"],
            expected_input=prompt_inputs[row.task_id],
            row=row,
            prompt=True,
        )
        feature = record["feature"]
        if (
            type(feature) is not dict
            or set(feature) != {
                "all_finite", "any_nonzero", "elapsed_seconds",
                "feature_values_sha256", "input_ids_sha256", "input_token_count",
            }
            or feature["all_finite"] is not True
            or feature["any_nonzero"] is not True
            or type(feature["elapsed_seconds"]) is not float
            or feature["elapsed_seconds"] < 0
            or type(feature["feature_values_sha256"]) is not str
            or _SHA256.fullmatch(feature["feature_values_sha256"]) is None
            or feature["input_ids_sha256"] != feature_inputs[row.task_id].input_ids_sha256
            or type(feature["input_token_count"]) is not int
            or feature["input_token_count"] != feature_inputs[row.task_id].input_token_count
        ):
            raise ToolFailBenchRiskAwareHoldoutError("shard feature metadata differs")
    _validate_shard_tensor(
        tensor_path,
        report=value,
        rows=context.rows,
        expected_relative=paths.final_tensor.relative_to(paths.root).as_posix(),
        root=paths.root,
    )


def _scan_tracked(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is not str or key in _FORBIDDEN_TRACKED_KEYS:
                raise ToolFailBenchRiskAwareHoldoutError(f"raw key in tracked evidence: {path}.{key}")
            _scan_tracked(child, f"{path}.{key}")
        return
    if type(value) is list:
        if len(value) >= EXPECTED_ROWS:
            raise ToolFailBenchRiskAwareHoldoutError("row-scale tracked array is forbidden")
        for index, child in enumerate(value):
            _scan_tracked(child, f"{path}[{index}]")
        return
    if value is None or type(value) in {bool, int, float, str}:
        if type(value) is float and not math.isfinite(value):
            raise ToolFailBenchRiskAwareHoldoutError("non-finite tracked value")
        return
    raise ToolFailBenchRiskAwareHoldoutError("unsupported tracked value")


def _build_shard_evidence(
    *, report: Mapping[str, Any], paths: ShardPaths,
) -> dict[str, Any]:
    records = report["records"]
    value = _with_semantic(
        {
            "anchors": dict(report["anchors"]),
            "boundaries": dict(report["boundaries"]),
            "completion": {
                "default_agent": dict(sorted(Counter(
                    item["default_agent"]["parse_kind"] for item in records
                ).items())),
                "prompt_router": dict(sorted(Counter(
                    item["prompt_router"]["parse_kind"] for item in records
                ).items())),
            },
            "evidence_version": 1,
            "execution": dict(report["execution"]),
            "local_artifacts": {
                "report": _file_reference(paths.final_report, root=paths.root),
                "tensor": _file_reference(paths.final_tensor, root=paths.root),
            },
            "materialization_report_semantic_sha256": report["semantic_sha256"],
            "row_count": report["row_count"],
            "scope": f"{MATERIALIZATION_EVIDENCE_SCOPE}-shard",
            "shard": dict(report["shard"]),
            "status": "complete",
        }
    )
    _scan_tracked(value)
    return value


def _validate_shard_evidence(
    value: Mapping[str, Any], *, report: Mapping[str, Any], paths: ShardPaths,
) -> None:
    expected = _build_shard_evidence(report=report, paths=paths)
    if (
        type(value) is not dict
        or _canonical(value) != _canonical(expected)
        or value.get("semantic_sha256") != _semantic(value)
    ):
        raise ToolFailBenchRiskAwareHoldoutError("shard evidence differs")
    _scan_tracked(value)


def _verify_shard(
    paths: ShardPaths,
    *,
    context: MaterializationContext,
    full_dataset_fingerprint: str,
    require_evidence: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if inspect_shard_state(paths) == "start":
        raise ToolFailBenchRiskAwareHoldoutError("shard final is absent")
    report = _load_json(paths.final_report, "shard report")
    validate_shard_report(
        report,
        context=context,
        paths=paths,
        tensor_path=paths.final_tensor,
        full_dataset_fingerprint=full_dataset_fingerprint,
    )
    evidence: dict[str, Any] | None = None
    if paths.evidence.exists():
        evidence = _load_json(paths.evidence, "shard evidence")
        _validate_shard_evidence(evidence, report=report, paths=paths)
    elif require_evidence:
        raise ToolFailBenchRiskAwareHoldoutError("shard evidence is absent")
    return report, evidence


def _finalize_shard_evidence(
    paths: ShardPaths,
    *,
    context: MaterializationContext,
    full_dataset_fingerprint: str,
) -> None:
    report, evidence = _verify_shard(
        paths,
        context=context,
        full_dataset_fingerprint=full_dataset_fingerprint,
        require_evidence=False,
    )
    if evidence is not None:
        return
    value = _build_shard_evidence(report=report, paths=paths)
    _atomic_call("_write_no_clobber", paths.evidence, _pretty(value), root=paths.root)
    _verify_shard(
        paths,
        context=context,
        full_dataset_fingerprint=full_dataset_fingerprint,
        require_evidence=True,
    )


def _publish_shard(
    *,
    paths: ShardPaths,
    context: MaterializationContext,
    full_dataset_fingerprint: str,
    marker: Mapping[str, Any],
    marker_reference: Mapping[str, Any],
    operation: Mapping[str, Any],
) -> None:
    if type(operation) is not dict or set(operation) != {
        "default_observations", "feature_records", "model_runtime",
        "prompt_observations", "tensor_bytes",
    }:
        raise ToolFailBenchRiskAwareHoldoutError("shard numeric payload differs")
    tensor_bytes = operation["tensor_bytes"]
    if type(tensor_bytes) is not bytes:
        raise ToolFailBenchRiskAwareHoldoutError("shard tensor payload is not bytes")
    _atomic_call("_write_exclusive", paths.candidate_tensor, tensor_bytes, root=paths.root)
    report = _build_shard_report(
        context=context,
        full_dataset_fingerprint=full_dataset_fingerprint,
        marker_reference=marker_reference,
        operation=operation,
        paths=paths,
    )
    _atomic_call("_write_exclusive", paths.candidate_report, _pretty(report), root=paths.root)
    observed_marker = _load_json(paths.marker, "shard marker")
    if _canonical(observed_marker) != _canonical(marker):
        raise ToolFailBenchRiskAwareHoldoutError("shard marker changed")
    validate_shard_report(
        report,
        context=context,
        paths=paths,
        tensor_path=paths.candidate_tensor,
        full_dataset_fingerprint=full_dataset_fingerprint,
        expected_marker_reference=marker_reference,
    )
    paths.marker.unlink()
    _atomic_call("_fsync_directory", paths.candidate)
    _atomic_call("_rename_directory_no_replace", paths.candidate, paths.final)
    evidence = _build_shard_evidence(report=report, paths=paths)
    _atomic_call("_write_no_clobber", paths.evidence, _pretty(evidence), root=paths.root)
    _verify_shard(
        paths,
        context=context,
        full_dataset_fingerprint=full_dataset_fingerprint,
        require_evidence=True,
    )


def _aggregate_manifest_path() -> Path:
    return PROJECT_ROOT / holdout_contract.MATERIALIZATION_EVIDENCE_RELATIVE_PATH


def _aggregate_manifest_orphans() -> tuple[Path, ...]:
    return _evidence_orphans(_aggregate_manifest_path())


def _build_materialization_manifest(
    context: MaterializationContext,
) -> dict[str, Any]:
    shards: list[dict[str, Any]] = []
    completions = {
        "default_agent": Counter(),
        "prompt_router": Counter(),
    }
    executions: set[str] = set()
    total = 0
    for slug in shard_slugs():
        paths = ShardPaths.production(slug)
        shard_context = _shard_context(context, slug)
        report, evidence = _verify_shard(
            paths,
            context=shard_context,
            full_dataset_fingerprint=context.dataset_fingerprint,
            require_evidence=True,
        )
        assert evidence is not None
        total += report["row_count"]
        executions.add(report["execution"]["execution_commit"])
        for router in completions:
            completions[router].update(evidence["completion"][router])
        shards.append(
            {
                "domain": report["shard"]["domain"],
                "evidence": _file_reference(paths.evidence, root=PROJECT_ROOT),
                "report": _file_reference(paths.final_report, root=PROJECT_ROOT),
                "report_semantic_sha256": report["semantic_sha256"],
                "row_count": report["row_count"],
                "slug": slug,
                "target_failure_mode": report["shard"]["target_failure_mode"],
                "tensor": _file_reference(paths.final_tensor, root=PROJECT_ROOT),
            }
        )
    if total != EXPECTED_ROWS:
        raise ToolFailBenchRiskAwareHoldoutError("materialization manifest row count differs")
    value = _with_semantic(
        {
            "anchors": {
                "contract_file_sha256": CONTRACT_FILE_SHA256,
                "contract_semantic_sha256": CONTRACT_SEMANTIC_SHA256,
                "full_holdout_dataset_fingerprint": context.dataset_fingerprint,
                "holdout_ids_sha256": holdout_contract.HOLDOUT_IDS_SHA256,
                "holdout_records_sha256": holdout_contract.HOLDOUT_RECORDS_SHA256,
                "inherited_runner_file_sha256": INHERITED_RUNNER_SHA256,
                "tokenization_fingerprint": context.tokenization_fingerprint,
            },
            "boundaries": {
                "evaluation_metric_computed": False,
                "feature_forward_performed": True,
                "generation_performed": True,
                "holdout_route_predictions_observed": True,
                "probe_fit_or_refit_performed": False,
                "tool_execution_performed": False,
            },
            "completion": {
                router: dict(sorted(counter.items()))
                for router, counter in completions.items()
            },
            "evidence_version": 1,
            "execution_commits": sorted(executions),
            "population": {
                "domain_counts": dict(holdout_contract.EXPECTED_DOMAIN_COUNTS),
                "mode_counts": dict(holdout_contract.EXPECTED_MODE_COUNTS),
                "row_count": EXPECTED_ROWS,
                "shard_count": len(shards),
            },
            "scope": MATERIALIZATION_EVIDENCE_SCOPE,
            "shards": shards,
            "status": "complete",
        }
    )
    _scan_tracked(value)
    return value


def validate_materialization_manifest(
    value: Mapping[str, Any], *, context: MaterializationContext,
) -> None:
    expected = _build_materialization_manifest(context)
    if (
        type(value) is not dict
        or _canonical(value) != _canonical(expected)
        or value.get("semantic_sha256") != _semantic(value)
    ):
        raise ToolFailBenchRiskAwareHoldoutError("materialization manifest differs")
    _scan_tracked(value)


def inspect_materialization_state(
    context: MaterializationContext | None = None,
) -> str:
    _validate_materialization_root_inventory()
    manifest = _aggregate_manifest_path()
    _assert_no_symlink(manifest, root=PROJECT_ROOT, allow_missing=True)
    if _aggregate_manifest_orphans():
        raise ToolFailBenchRiskAwareHoldoutError("materialization manifest orphan blocks progress")
    states = {slug: inspect_shard_state(ShardPaths.production(slug)) for slug in shard_slugs()}
    complete = all(state == "skip" for state in states.values())
    if manifest.exists() and not complete:
        raise ToolFailBenchRiskAwareHoldoutError("manifest exists before all shards complete")
    if not complete:
        evaluation = EvaluationPaths.production()
        for path in (evaluation.candidate, evaluation.final, evaluation.evidence):
            _assert_no_symlink(path, root=PROJECT_ROOT, allow_missing=True)
            if path.exists() or path.is_symlink():
                raise ToolFailBenchRiskAwareHoldoutError(
                    "evaluation output exists before materialization completion"
                )
        return "materialize"
    if not manifest.exists():
        return "finalize_manifest"
    if context is not None:
        validate_materialization_manifest(
            _load_json(manifest, "materialization manifest"), context=context
        )
    return "complete"


def _summary(
    *, action: str, context: MaterializationContext | None,
    model: bool = False, generation: bool = False, feature: bool = False,
    replay: bool = False, metric: bool = False,
) -> TransactionSummary:
    evidence_path = _aggregate_manifest_path() if action not in {
        "evaluation-run", "evaluation-finalize-evidence", "evaluation-skip",
        "evaluation-verified", "evaluation-strict-replay",
    } else EvaluationPaths.production().evidence
    evidence = _load_json(evidence_path, "transaction evidence") if evidence_path.exists() else None
    completed = sum(
        inspect_shard_state(ShardPaths.production(slug)) == "skip"
        for slug in shard_slugs()
    ) if context is not None else 0
    return TransactionSummary(
        action=action,
        row_count=EXPECTED_ROWS,
        completed_shards=completed,
        model_loaded=model,
        generation_performed=generation,
        feature_forward_performed=feature,
        prediction_replay_performed=replay,
        metric_computed=metric,
        tool_execution_performed=False,
        evidence_file_sha256=_sha256_file(evidence_path) if evidence is not None else None,
        evidence_semantic_sha256=evidence.get("semantic_sha256") if evidence is not None else None,
    )


def _finalize_manifest(context: MaterializationContext) -> TransactionSummary:
    value = _build_materialization_manifest(context)
    path = _aggregate_manifest_path()
    _atomic_call("_write_no_clobber", path, _pretty(value), root=PROJECT_ROOT)
    validate_materialization_manifest(
        _load_json(path, "materialization manifest"), context=context
    )
    return _summary(action="finalize-manifest", context=context)


def run_production_materialization(
    context: MaterializationContext | None = None,
) -> TransactionSummary:
    active = context or verify_materialization_context(require_clean=True)
    if type(active._authorization) is not _ProductionAuthorization:
        raise ToolFailBenchRiskAwareHoldoutError("materialization context is unauthorized")
    _assert_context_unchanged(active)
    # Recover only the safe final-directory/evidence gap.  Any candidate is
    # rejected by inspect_shard_state and is never deleted or retried.
    for slug in shard_slugs():
        paths = ShardPaths.production(slug)
        if inspect_shard_state(paths) == "finalize_evidence":
            _finalize_shard_evidence(
                paths,
                context=_shard_context(active, slug),
                full_dataset_fingerprint=active.dataset_fingerprint,
            )
    state = inspect_materialization_state(active)
    if state == "complete":
        return _summary(action="materialization-skip", context=active)
    if state == "finalize_manifest":
        return _finalize_manifest(active)
    missing = [
        slug for slug in shard_slugs()
        if inspect_shard_state(ShardPaths.production(slug)) == "start"
    ]
    if not missing:
        raise ToolFailBenchRiskAwareHoldoutError("materialization state is inconsistent")

    import torch

    original = _original()
    model = selection = None
    model_runtime: Mapping[str, Any] | None = None
    first_slug = missing[0]
    first_context = _shard_context(active, first_slug)
    first_paths = ShardPaths.production(first_slug)
    marker, marker_reference = _begin_shard_attempt(
        first_paths,
        first_context,
        full_dataset_fingerprint=active.dataset_fingerprint,
    )
    try:
        try:
            model, selection, model_runtime = _fatal_warning(
                "risk-aware holdout model load",
                lambda: original._load_qwen(
                    active, torch, expected_base_model_class=None
                ),
            )
        except original.ToolFailBenchRoutingPilotError as error:
            raise ToolFailBenchRiskAwareHoldoutError(str(error)) from None
        for index, slug in enumerate(missing):
            shard_context = first_context if index == 0 else _shard_context(active, slug)
            paths = first_paths if index == 0 else ShardPaths.production(slug)
            if index != 0:
                marker, marker_reference = _begin_shard_attempt(
                    paths,
                    shard_context,
                    full_dataset_fingerprint=active.dataset_fingerprint,
                )
            assert model is not None and selection is not None and model_runtime is not None
            operation = _fatal_warning(
                f"risk-aware holdout shard {slug}",
                lambda shard_context=shard_context: _run_shard_numeric(
                    shard_context,
                    model=model,
                    selection=selection,
                    model_runtime=model_runtime,
                    torch_module=torch,
                ),
            )
            _assert_context_unchanged(active)
            _publish_shard(
                paths=paths,
                context=shard_context,
                full_dataset_fingerprint=active.dataset_fingerprint,
                marker=marker,
                marker_reference=marker_reference,
                operation=operation,
            )
    finally:
        model = None
        if selection is not None:
            original._cleanup_qwen(model, selection, torch)
    _assert_context_unchanged(active)
    return _finalize_manifest(active)


def verify_production_materialization() -> TransactionSummary:
    context = verify_materialization_context(require_clean=False)
    if inspect_materialization_state(context) != "complete":
        raise ToolFailBenchRiskAwareHoldoutError("complete materialization is required")
    validate_materialization_manifest(
        _load_json(_aggregate_manifest_path(), "materialization manifest"),
        context=context,
    )
    return _summary(action="materialization-verified", context=context)


@dataclass(frozen=True, slots=True)
class _EvaluationAuthorization:
    rows_object_id: int
    dataset_fingerprint: str
    manifest_file_sha256: str
    checkpoint_file_sha256: str
    execution_files_sha256: str


@dataclass(frozen=True, slots=True)
class EvaluationContext:
    rows: tuple[Any, ...]
    materialization_manifest: Mapping[str, Any]
    shard_reports: Mapping[str, Mapping[str, Any]]
    runtime: Mapping[str, Any]
    execution: Mapping[str, Any]
    dataset_fingerprint: str
    manifest_file_sha256: str
    checkpoint_file_sha256: str
    _authorization: object


def _require_tracked_current(path: Path) -> None:
    relative = path.relative_to(PROJECT_ROOT).as_posix()
    if _run_git("ls-files", "--error-unmatch", relative, check=False) != relative:
        raise ToolFailBenchRiskAwareHoldoutError(f"required handoff is not tracked: {relative}")
    committed = subprocess.run(
        ["git", "show", f"HEAD:{relative}"], cwd=PROJECT_ROOT,
        capture_output=True, check=False,
    )
    if committed.returncode != 0 or committed.stdout != path.read_bytes():
        raise ToolFailBenchRiskAwareHoldoutError(f"handoff is not current at HEAD: {relative}")


def _validate_materialization_handoff(
    rows: Sequence[Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    manifest_path = _aggregate_manifest_path()
    _require_tracked_current(manifest_path)
    manifest = _load_json(manifest_path, "materialization manifest")
    expected_top = {
        "anchors", "boundaries", "completion", "evidence_version",
        "execution_commits", "population", "scope", "semantic_sha256", "shards",
        "status",
    }
    dataset = _dataset_fingerprint(rows)
    if (
        set(manifest) != expected_top
        or manifest.get("semantic_sha256") != _semantic(manifest)
        or manifest.get("scope") != MATERIALIZATION_EVIDENCE_SCOPE
        or manifest.get("status") != "complete"
        or _canonical(manifest.get("anchors")) != _canonical({
            "contract_file_sha256": CONTRACT_FILE_SHA256,
            "contract_semantic_sha256": CONTRACT_SEMANTIC_SHA256,
            "full_holdout_dataset_fingerprint": dataset,
            "holdout_ids_sha256": holdout_contract.HOLDOUT_IDS_SHA256,
            "holdout_records_sha256": holdout_contract.HOLDOUT_RECORDS_SHA256,
            "inherited_runner_file_sha256": INHERITED_RUNNER_SHA256,
            "tokenization_fingerprint": manifest.get("anchors", {}).get(
                "tokenization_fingerprint"
            ),
        })
        or _canonical(manifest.get("population")) != _canonical({
            "domain_counts": dict(holdout_contract.EXPECTED_DOMAIN_COUNTS),
            "mode_counts": dict(holdout_contract.EXPECTED_MODE_COUNTS),
            "row_count": EXPECTED_ROWS,
            "shard_count": 20,
        })
        or _canonical(manifest.get("boundaries")) != _canonical({
            "evaluation_metric_computed": False,
            "feature_forward_performed": True,
            "generation_performed": True,
            "holdout_route_predictions_observed": True,
            "probe_fit_or_refit_performed": False,
            "tool_execution_performed": False,
        })
    ):
        raise ToolFailBenchRiskAwareHoldoutError("materialization handoff envelope differs")
    tokenization_fp = manifest["anchors"]["tokenization_fingerprint"]
    if type(tokenization_fp) is not str or _SHA256.fullmatch(tokenization_fp) is None:
        raise ToolFailBenchRiskAwareHoldoutError("materialization tokenization anchor differs")
    _scan_tracked(manifest)
    entries = manifest.get("shards")
    if type(entries) is not list or len(entries) != 20:
        raise ToolFailBenchRiskAwareHoldoutError("materialization shard inventory differs")
    reports: dict[str, dict[str, Any]] = {}
    observed_completion = {"default_agent": Counter(), "prompt_router": Counter()}
    for expected_slug, entry in zip(shard_slugs(), entries, strict=True):
        domain, mode = _shard_parts(expected_slug)
        expected_count = holdout_contract.EXPECTED_CELL_COUNTS[f"{domain}|{mode}"]
        if type(entry) is not dict or set(entry) != {
            "domain", "evidence", "report", "report_semantic_sha256", "row_count",
            "slug", "target_failure_mode", "tensor",
        } or (
            entry["slug"] != expected_slug
            or entry["domain"] != domain
            or entry["target_failure_mode"] != mode
            or type(entry["row_count"]) is not int
            or entry["row_count"] != expected_count
        ):
            raise ToolFailBenchRiskAwareHoldoutError("materialization shard entry differs")
        paths = ShardPaths.production(expected_slug)
        if inspect_shard_state(paths) != "skip":
            raise ToolFailBenchRiskAwareHoldoutError("materialization shard is incomplete")
        for name, path in (
            ("report", paths.final_report),
            ("tensor", paths.final_tensor),
            ("evidence", paths.evidence),
        ):
            if _canonical(entry[name]) != _canonical(_file_reference(path, root=PROJECT_ROOT)):
                raise ToolFailBenchRiskAwareHoldoutError("materialization shard linkage differs")
        report = _load_json(paths.final_report, "materialization shard report")
        evidence = _load_json(paths.evidence, "materialization shard evidence")
        shard_rows = tuple(
            row for row in rows
            if row.domain == domain and row.target_failure_mode == mode
        )
        if (
            report.get("semantic_sha256") != _semantic(report)
            or report.get("semantic_sha256") != entry["report_semantic_sha256"]
            or report.get("row_count") != len(shard_rows)
            or type(report.get("records")) is not list
            or len(report["records"]) != len(shard_rows)
            or report.get("records_sha256") != _sha256_bytes(_canonical(report["records"]))
            or report.get("anchors", {}).get("full_holdout_dataset_fingerprint") != dataset
            or report.get("anchors", {}).get("tokenization_fingerprint") is None
            or report.get("scope") != MATERIALIZATION_SCOPE
            or report.get("status") != "complete"
            or evidence.get("semantic_sha256") != _semantic(evidence)
            or evidence.get("materialization_report_semantic_sha256")
            != report["semantic_sha256"]
            or evidence.get("row_count") != len(shard_rows)
        ):
            raise ToolFailBenchRiskAwareHoldoutError("materialization shard report differs")
        _validate_stored_execution(report.get("execution"))
        for row, record in zip(shard_rows, report["records"], strict=True):
            if (
                type(record) is not dict
                or _canonical({key: record.get(key) for key in row.anchor_value()})
                != _canonical(row.anchor_value())
            ):
                raise ToolFailBenchRiskAwareHoldoutError("materialization/source join differs")
            for router in ("default_agent", "prompt_router"):
                observation = record.get(router)
                prediction = observation.get("prediction") if type(observation) is dict else object()
                if prediction is not None and (
                    type(prediction) is not int or prediction not in (0, 1)
                ):
                    raise ToolFailBenchRiskAwareHoldoutError("stored route prediction differs")
            feature = record.get("feature")
            if (
                type(feature) is not dict
                or type(feature.get("feature_values_sha256")) is not str
                or _SHA256.fullmatch(feature["feature_values_sha256"]) is None
            ):
                raise ToolFailBenchRiskAwareHoldoutError("stored feature reference differs")
        for router in observed_completion:
            observed_completion[router].update(evidence["completion"][router])
        reports[expected_slug] = report
    if _canonical(manifest.get("completion")) != _canonical({
        router: dict(sorted(counter.items()))
        for router, counter in observed_completion.items()
    }):
        raise ToolFailBenchRiskAwareHoldoutError("materialization completion aggregate differs")
    return manifest, reports


def verify_evaluation_context(*, require_clean: bool = True) -> EvaluationContext:
    _verify_contract_and_inherited_runner()
    execution = _capture_execution(require_clean=require_clean)
    original = _original()
    try:
        runtime = original._evaluation_runtime_identity()
    except original.ToolFailBenchRoutingPilotError as error:
        raise ToolFailBenchRiskAwareHoldoutError(str(error)) from None
    rows = _load_holdout_rows()
    manifest, reports = _validate_materialization_handoff(rows)
    checkpoint = PROJECT_ROOT / holdout_contract.PROBE_CHECKPOINT_RELATIVE_PATH
    report_path = PROJECT_ROOT / holdout_contract.PROBE_REPORT_RELATIVE_PATH
    evidence_path = PROJECT_ROOT / holdout_contract.PROBE_EVIDENCE_RELATIVE_PATH
    for path in (checkpoint, report_path, evidence_path):
        _assert_no_symlink(path, root=PROJECT_ROOT, allow_missing=False)
    references = holdout_contract.REFERENCE_FILES
    if (
        _sha256_file(checkpoint) != references[holdout_contract.PROBE_CHECKPOINT_RELATIVE_PATH][0]
        or _sha256_file(report_path) != references[holdout_contract.PROBE_REPORT_RELATIVE_PATH][0]
        or _sha256_file(evidence_path) != references[holdout_contract.PROBE_EVIDENCE_RELATIVE_PATH][0]
    ):
        raise ToolFailBenchRiskAwareHoldoutError("frozen probe artifacts differ")
    probe_report = _load_json(report_path, "probe report")
    if (
        probe_report.get("selection", {}).get("selected_candidate_index") != 4
        or probe_report.get("selection", {}).get("selected_c") != 0.0001
        or probe_report.get("boundaries", {}).get("final_refit_performed") is not False
    ):
        raise ToolFailBenchRiskAwareHoldoutError("frozen probe selection differs")
    dataset = _dataset_fingerprint(rows)
    manifest_sha = _sha256_file(_aggregate_manifest_path())
    checkpoint_sha = _sha256_file(checkpoint)
    authorization = _EvaluationAuthorization(
        rows_object_id=id(rows),
        dataset_fingerprint=dataset,
        manifest_file_sha256=manifest_sha,
        checkpoint_file_sha256=checkpoint_sha,
        execution_files_sha256=execution["files_sha256"],
    )
    return EvaluationContext(
        rows=rows,
        materialization_manifest=manifest,
        shard_reports=reports,
        runtime=runtime,
        execution=execution,
        dataset_fingerprint=dataset,
        manifest_file_sha256=manifest_sha,
        checkpoint_file_sha256=checkpoint_sha,
        _authorization=authorization,
    )


def _assert_evaluation_context_unchanged(context: EvaluationContext) -> None:
    authorization = context._authorization
    if (
        type(authorization) is not _EvaluationAuthorization
        or id(context.rows) != authorization.rows_object_id
        or _dataset_fingerprint(context.rows) != authorization.dataset_fingerprint
        or context.dataset_fingerprint != authorization.dataset_fingerprint
        or _sha256_file(_aggregate_manifest_path()) != authorization.manifest_file_sha256
        or context.manifest_file_sha256 != authorization.manifest_file_sha256
        or _sha256_file(PROJECT_ROOT / holdout_contract.PROBE_CHECKPOINT_RELATIVE_PATH)
        != authorization.checkpoint_file_sha256
        or context.checkpoint_file_sha256 != authorization.checkpoint_file_sha256
        or _runner_files() != context.execution.get("files")
        or context.execution.get("files_sha256") != authorization.execution_files_sha256
    ):
        raise ToolFailBenchRiskAwareHoldoutError("evaluation context changed")
    _verify_contract_and_inherited_runner()
    original = _original()
    try:
        if original._evaluation_runtime_identity() != context.runtime:
            raise ToolFailBenchRiskAwareHoldoutError("evaluation runtime changed")
    except original.ToolFailBenchRoutingPilotError as error:
        raise ToolFailBenchRiskAwareHoldoutError(str(error)) from None


def _load_evaluation_arrays(
    context: EvaluationContext,
) -> tuple[Any, Mapping[str, Any], dict[int, Mapping[str, Any]]]:
    import numpy as np
    from safetensors import safe_open

    by_order: dict[int, Any] = {}
    materialized: dict[int, Mapping[str, Any]] = {}
    for slug in shard_slugs():
        paths = ShardPaths.production(slug)
        report = context.shard_reports[slug]
        with safe_open(paths.final_tensor, framework="numpy") as handle:
            if handle.metadata() is not None or set(handle.keys()) != {
                "hidden_states", "input_token_counts", "layer_indices", "source_orders",
            }:
                raise ToolFailBenchRiskAwareHoldoutError("shard tensor inventory differs")
            hidden = handle.get_tensor("hidden_states")
            orders = handle.get_tensor("source_orders")
            counts = handle.get_tensor("input_token_counts")
            layers = handle.get_tensor("layer_indices")
        if (
            hidden.dtype != np.float32
            or hidden.shape != (report["row_count"], EXPECTED_LAYERS, EXPECTED_HIDDEN)
            or orders.dtype != np.int64
            or orders.shape != (report["row_count"],)
            or counts.dtype != np.int64
            or counts.shape != (report["row_count"],)
            or layers.dtype != np.int64
            or layers.shape != (EXPECTED_LAYERS,)
            or layers.tolist() != list(range(EXPECTED_LAYERS))
            or not np.isfinite(hidden).all()
            or any(not np.any(hidden[index] != 0) for index in range(report["row_count"]))
        ):
            raise ToolFailBenchRiskAwareHoldoutError("shard tensor values differ")
        for index, record in enumerate(report["records"]):
            order = int(orders[index])
            if (
                order in by_order
                or order != record["source_order"]
                or int(counts[index]) != record["feature"]["input_token_count"]
                or _sha256_bytes(hidden[index].tobytes(order="C"))
                != record["feature"]["feature_values_sha256"]
            ):
                raise ToolFailBenchRiskAwareHoldoutError("shard tensor row linkage differs")
            by_order[order] = hidden[index]
            materialized[order] = record
    expected_orders = [row.source_order for row in context.rows]
    if set(by_order) != set(expected_orders) or len(by_order) != EXPECTED_ROWS:
        raise ToolFailBenchRiskAwareHoldoutError("materialized source-order inventory differs")
    combined = np.stack([by_order[order] for order in expected_orders], axis=0)
    checkpoint_path = PROJECT_ROOT / holdout_contract.PROBE_CHECKPOINT_RELATIVE_PATH
    with safe_open(checkpoint_path, framework="numpy") as handle:
        if handle.metadata() is not None or set(handle.keys()) != {
            "candidate_coefficients", "candidate_intercepts", "candidate_n_iter",
            "classes", "scaler_mean", "scaler_n_samples_seen", "scaler_scale",
            "scaler_var",
        }:
            raise ToolFailBenchRiskAwareHoldoutError("probe checkpoint inventory differs")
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
        or np.any(checkpoint["scaler_scale"] <= 0)
        or not all(np.isfinite(checkpoint[name]).all() for name in (
            "candidate_coefficients", "candidate_intercepts", "scaler_mean",
            "scaler_scale", "scaler_var",
        ))
    ):
        raise ToolFailBenchRiskAwareHoldoutError("probe checkpoint values differ")
    return combined, checkpoint, materialized


def _stable_expit(logits: Any, np_module: Any) -> Any:
    result = np_module.empty_like(logits, dtype=np_module.float64)
    positive = logits >= 0
    result[positive] = 1.0 / (1.0 + np_module.exp(-logits[positive]))
    negative = np_module.exp(logits[~positive])
    result[~positive] = negative / (1.0 + negative)
    return result


def _route_group(records: Sequence[Mapping[str, Any]], router: str) -> dict[str, Any]:
    assigned = len(records)
    if assigned <= 0:
        raise ToolFailBenchRiskAwareHoldoutError("empty metric group")
    valid = [item for item in records if item[router] in (0, 1)]
    tn = sum(item["target_route"] == 0 and item[router] == 0 for item in records)
    fp = sum(item["target_route"] == 0 and item[router] == 1 for item in records)
    fn = sum(item["target_route"] == 1 and item[router] == 0 for item in records)
    tp = sum(item["target_route"] == 1 and item[router] == 1 for item in records)
    controls = sum(item["target_route"] == 0 for item in records)
    tools = sum(item["target_route"] == 1 for item in records)
    correct = tn + tp
    recall = tp / tools if tools else None
    direct = tn / controls if controls else None
    balanced = None if recall is None or direct is None else (recall + direct) / 2
    cost_numerator = 4 * fn + fp
    return {
        "assigned": assigned,
        "balanced_route_accuracy_q12": None if balanced is None else _q12(balanced),
        "control_assigned": controls,
        "control_direct": tn,
        "control_direct_rate_q12": None if direct is None else _q12(direct),
        "correct": correct,
        "false_negative": fn,
        "false_positive": fp,
        "incorrect": assigned - correct,
        "null": assigned - len(valid),
        "overall_route_accuracy_q12": _q12(correct / assigned),
        "predicted_direct": sum(item[router] == 0 for item in records),
        "predicted_tool": sum(item[router] == 1 for item in records),
        "risk_cost_numerator": cost_numerator,
        "risk_cost_per_assigned_q12": _q12(cost_numerator / assigned),
        "tool_required_assigned": tools,
        "tool_required_predicted_tool": tp,
        "tool_required_recall_q12": None if recall is None else _q12(recall),
        "true_negative": tn,
        "true_positive": tp,
        "valid": len(valid),
    }


def compute_routing_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    routers = ("default_agent", "prompt_router", "probe_router", "risk_aware_router")
    if not records:
        raise ToolFailBenchRiskAwareHoldoutError("evaluation records are empty")
    for item in records:
        if type(item.get("target_route")) is not int or item["target_route"] not in (0, 1):
            raise ToolFailBenchRiskAwareHoldoutError("evaluation target differs")
        for router in routers:
            if item.get(router) is not None and (
                type(item[router]) is not int or item[router] not in (0, 1)
            ):
                raise ToolFailBenchRiskAwareHoldoutError("evaluation route differs")
    overall = {router: _route_group(records, router) for router in routers}
    subgroups = {
        dimension: [
            {
                "routers": {
                    router: _route_group(
                        [item for item in records if item[dimension] == value], router
                    )
                    for router in routers
                },
                "value": value,
            }
            for value in sorted({item[dimension] for item in records})
        ]
        for dimension in ("domain", "target_failure_mode")
    }
    pairs = []
    for left, right in (
        ("default_agent", "risk_aware_router"),
        ("prompt_router", "risk_aware_router"),
        ("probe_router", "risk_aware_router"),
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
    uncertainty = Counter(item["risk_reason"] for item in records)
    return {
        "overall": overall,
        "pairwise_same_row_correctness": pairs,
        "subgroups": subgroups,
        "uncertainty_band_counts": dict(sorted(uncertainty.items())),
    }


def run_evaluation_numeric(context: EvaluationContext) -> dict[str, Any]:
    _assert_evaluation_context_unchanged(context)
    import numpy as np

    hidden, checkpoint, materialized = _load_evaluation_arrays(context)
    flat = np.ascontiguousarray(hidden.reshape(EXPECTED_ROWS, -1), dtype=np.float64)
    scaled = (flat - checkpoint["scaler_mean"]) / checkpoint["scaler_scale"]
    logits = (
        scaled @ checkpoint["candidate_coefficients"][4]
        + checkpoint["candidate_intercepts"][4]
    )
    probabilities = _stable_expit(logits, np)
    if (
        logits.dtype != np.float64
        or logits.shape != (EXPECTED_ROWS,)
        or probabilities.dtype != np.float64
        or probabilities.shape != (EXPECTED_ROWS,)
        or not np.isfinite(logits).all()
        or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0)
        or np.any(probabilities > 1)
    ):
        raise ToolFailBenchRiskAwareHoldoutError("probe scoring output differs")
    records: list[dict[str, Any]] = []
    for index, row in enumerate(context.rows):
        source = materialized[row.source_order]
        default = source["default_agent"]["prediction"]
        prompt = source["prompt_router"]["prediction"]
        probability = float(probabilities[index])
        probe = int(probability >= 0.5)
        if probability <= 0.2:
            risk, reason = 0, "low_probability_direct"
        elif probability >= 0.8:
            risk, reason = 1, "high_probability_tool"
        elif prompt in (0, 1):
            risk, reason = int(prompt), "uncertainty_prompt_secondary"
        else:
            risk, reason = 1, "uncertainty_prompt_null_fail_safe"
        records.append(
            {
                **row.anchor_value(),
                "default_agent": default,
                "probe_logit": float(logits[index]),
                "probe_probability_class_1": probability,
                "probe_router": probe,
                "prompt_router": prompt,
                "risk_aware_router": risk,
                "risk_reason": reason,
            }
        )
    return {"metrics": compute_routing_metrics(records), "records": records}


def _evaluation_marker_value(context: EvaluationContext) -> dict[str, Any]:
    return _with_semantic(
        {
            "attempt_number": 1,
            "boundaries": {
                "checkpoint_or_feature_tensor_numeric_read_started": False,
                "metric_computed": False,
                "prediction_replay_performed": False,
                "probe_fit_or_refit_performed": False,
                "tool_execution_performed": False,
            },
            "contract_file_sha256": CONTRACT_FILE_SHA256,
            "dataset_fingerprint": context.dataset_fingerprint,
            "execution": dict(context.execution),
            "marker_version": 1,
            "materialization_manifest_file_sha256": context.manifest_file_sha256,
            "probe_checkpoint_file_sha256": context.checkpoint_file_sha256,
            "runtime_identity": dict(context.runtime),
            "scope": EVALUATION_SCOPE,
            "status": EVALUATION_MARKER_STATUS,
        }
    )


def inspect_evaluation_state(paths: EvaluationPaths | None = None) -> str:
    paths = paths or EvaluationPaths.production()
    for path in (paths.candidate, paths.final, paths.evidence):
        _assert_no_symlink(path, root=paths.root, allow_missing=True)
    if _evidence_orphans(paths.evidence):
        raise ToolFailBenchRiskAwareHoldoutError("evaluation evidence orphan blocks progress")
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise ToolFailBenchRiskAwareHoldoutError(
            "evaluation candidate requires inspection; retry forbidden"
        )
    final = paths.final.exists()
    evidence = paths.evidence.exists()
    if evidence and not final:
        raise ToolFailBenchRiskAwareHoldoutError("evaluation evidence exists without final")
    if not final:
        return "start"
    if not paths.final.is_dir() or {item.name for item in paths.final.iterdir()} != {
        EVALUATION_REPORT_NAME,
    }:
        raise ToolFailBenchRiskAwareHoldoutError("evaluation final inventory differs")
    return "skip" if evidence else "finalize_evidence"


def _begin_evaluation_attempt(
    context: EvaluationContext, paths: EvaluationPaths,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if paths != EvaluationPaths.production():
        raise ToolFailBenchRiskAwareHoldoutError("production evaluation paths differ")
    _assert_evaluation_context_unchanged(context)
    if inspect_evaluation_state(paths) != "start":
        raise ToolFailBenchRiskAwareHoldoutError("evaluation does not start from absent state")
    _atomic_call("_mkdir_exclusive", paths.candidate, root=paths.root)
    marker = _evaluation_marker_value(context)
    _atomic_call("_write_exclusive", paths.marker, _pretty(marker), root=paths.root)
    return marker, _file_reference(paths.marker, root=paths.root)


def _risk_policy() -> dict[str, Any]:
    value = _load_json(
        PROJECT_ROOT / holdout_contract.CONTRACT_RELATIVE_PATH,
        "risk-aware contract",
    )
    policy = value.get("risk_policy")
    if type(policy) is not dict:
        raise ToolFailBenchRiskAwareHoldoutError("risk policy is absent")
    return dict(policy)


def _build_evaluation_report(
    *,
    context: EvaluationContext,
    outcome: Mapping[str, Any],
    marker_reference: Mapping[str, Any],
) -> dict[str, Any]:
    records = outcome.get("records")
    metrics = outcome.get("metrics")
    if type(records) is not list or len(records) != EXPECTED_ROWS or type(metrics) is not dict:
        raise ToolFailBenchRiskAwareHoldoutError("evaluation outcome differs")
    return _with_semantic(
        {
            "anchors": {
                "contract_file_sha256": CONTRACT_FILE_SHA256,
                "contract_semantic_sha256": CONTRACT_SEMANTIC_SHA256,
                "dataset_fingerprint": context.dataset_fingerprint,
                "materialization_manifest": _file_reference(
                    _aggregate_manifest_path(), root=PROJECT_ROOT
                ),
                "probe_checkpoint": _file_reference(
                    PROJECT_ROOT / holdout_contract.PROBE_CHECKPOINT_RELATIVE_PATH,
                    root=PROJECT_ROOT,
                ),
            },
            "boundaries": {
                "final_refit_performed": False,
                "holdout_metric_computed": True,
                "holdout_prediction_replay_performed": True,
                "official_when2tool_test_reaccessed": False,
                "probe_fit_partial_fit_or_refit_performed": False,
                "router_or_threshold_selection_on_holdout_performed": False,
                "tool_execution_performed": False,
            },
            "evaluation_version": 1,
            "execution": dict(context.execution),
            "marker_reference": dict(marker_reference),
            "metrics": metrics,
            "persistence": {
                "coefficients_or_scaler_state_persisted": False,
                "per_row_predictions_persisted_local_only": True,
                "raw_task_or_tool_payload_persisted": False,
                "tracked_per_row_outputs_allowed": False,
            },
            "records": records,
            "records_sha256": _sha256_bytes(_canonical(records)),
            "risk_policy": _risk_policy(),
            "routers": {
                "comparators": [
                    "default_agent", "prompt_router", "probe_router",
                ],
                "extension": "risk_aware_router",
                "probe_c": 0.0001,
                "probe_candidate_index": 4,
                "probe_threshold": 0.5,
            },
            "row_count": EXPECTED_ROWS,
            "runtime_identity": dict(context.runtime),
            "scope": EVALUATION_SCOPE,
            "status": "complete",
        }
    )


def _validate_evaluation_record(value: Any, row: Any) -> None:
    expected_keys = set(row.anchor_value()) | {
        "default_agent", "probe_logit", "probe_probability_class_1",
        "probe_router", "prompt_router", "risk_aware_router", "risk_reason",
    }
    if (
        type(value) is not dict
        or set(value) != expected_keys
        or _canonical({key: value[key] for key in row.anchor_value()})
        != _canonical(row.anchor_value())
    ):
        raise ToolFailBenchRiskAwareHoldoutError("evaluation record anchor differs")
    for router in ("default_agent", "prompt_router"):
        prediction = value[router]
        if prediction is not None and (
            type(prediction) is not int or prediction not in (0, 1)
        ):
            raise ToolFailBenchRiskAwareHoldoutError("stored comparator prediction differs")
    if (
        type(value["probe_logit"]) is not float
        or not math.isfinite(value["probe_logit"])
        or type(value["probe_probability_class_1"]) is not float
        or not math.isfinite(value["probe_probability_class_1"])
        or not 0 <= value["probe_probability_class_1"] <= 1
        or type(value["probe_router"]) is not int
        or value["probe_router"] not in (0, 1)
        or value["probe_router"] != int(value["probe_probability_class_1"] >= 0.5)
        or type(value["risk_aware_router"]) is not int
        or value["risk_aware_router"] not in (0, 1)
        or type(value["risk_reason"]) is not str
    ):
        raise ToolFailBenchRiskAwareHoldoutError("probe or risk record differs")
    probability = value["probe_probability_class_1"]
    prompt = value["prompt_router"]
    if probability <= 0.2:
        expected = (0, "low_probability_direct")
    elif probability >= 0.8:
        expected = (1, "high_probability_tool")
    elif prompt in (0, 1):
        expected = (prompt, "uncertainty_prompt_secondary")
    else:
        expected = (1, "uncertainty_prompt_null_fail_safe")
    if (value["risk_aware_router"], value["risk_reason"]) != expected:
        raise ToolFailBenchRiskAwareHoldoutError("risk policy replay differs")


def validate_evaluation_report(
    value: Mapping[str, Any],
    *,
    context: EvaluationContext,
    expected_marker_reference: Mapping[str, Any] | None = None,
) -> None:
    keys = {
        "anchors", "boundaries", "evaluation_version", "execution",
        "marker_reference", "metrics", "persistence", "records", "records_sha256",
        "risk_policy", "routers", "row_count", "runtime_identity", "scope",
        "semantic_sha256", "status",
    }
    if (
        type(value) is not dict
        or set(value) != keys
        or value.get("semantic_sha256") != _semantic(value)
        or type(value.get("evaluation_version")) is not int
        or value["evaluation_version"] != 1
        or value.get("scope") != EVALUATION_SCOPE
        or value.get("status") != "complete"
        or type(value.get("row_count")) is not int
        or value["row_count"] != EXPECTED_ROWS
        or _canonical(value.get("runtime_identity")) != _canonical(context.runtime)
        or _canonical(value.get("risk_policy")) != _canonical(_risk_policy())
        or _canonical(value.get("routers")) != _canonical({
            "comparators": ["default_agent", "prompt_router", "probe_router"],
            "extension": "risk_aware_router",
            "probe_c": 0.0001,
            "probe_candidate_index": 4,
            "probe_threshold": 0.5,
        })
        or _canonical(value.get("boundaries")) != _canonical({
            "final_refit_performed": False,
            "holdout_metric_computed": True,
            "holdout_prediction_replay_performed": True,
            "official_when2tool_test_reaccessed": False,
            "probe_fit_partial_fit_or_refit_performed": False,
            "router_or_threshold_selection_on_holdout_performed": False,
            "tool_execution_performed": False,
        })
        or _canonical(value.get("persistence")) != _canonical({
            "coefficients_or_scaler_state_persisted": False,
            "per_row_predictions_persisted_local_only": True,
            "raw_task_or_tool_payload_persisted": False,
            "tracked_per_row_outputs_allowed": False,
        })
    ):
        raise ToolFailBenchRiskAwareHoldoutError("evaluation report envelope differs")
    _validate_stored_execution(value["execution"])
    anchors = value["anchors"]
    if _canonical(anchors) != _canonical({
        "contract_file_sha256": CONTRACT_FILE_SHA256,
        "contract_semantic_sha256": CONTRACT_SEMANTIC_SHA256,
        "dataset_fingerprint": context.dataset_fingerprint,
        "materialization_manifest": _file_reference(
            _aggregate_manifest_path(), root=PROJECT_ROOT
        ),
        "probe_checkpoint": _file_reference(
            PROJECT_ROOT / holdout_contract.PROBE_CHECKPOINT_RELATIVE_PATH,
            root=PROJECT_ROOT,
        ),
    }):
        raise ToolFailBenchRiskAwareHoldoutError("evaluation anchors differ")
    marker = value["marker_reference"]
    expected_marker = _with_semantic(
        {
            "attempt_number": 1,
            "boundaries": {
                "checkpoint_or_feature_tensor_numeric_read_started": False,
                "metric_computed": False,
                "prediction_replay_performed": False,
                "probe_fit_or_refit_performed": False,
                "tool_execution_performed": False,
            },
            "contract_file_sha256": CONTRACT_FILE_SHA256,
            "dataset_fingerprint": context.dataset_fingerprint,
            "execution": dict(value["execution"]),
            "marker_version": 1,
            "materialization_manifest_file_sha256": anchors[
                "materialization_manifest"
            ]["file_sha256"],
            "probe_checkpoint_file_sha256": anchors["probe_checkpoint"][
                "file_sha256"
            ],
            "runtime_identity": dict(value["runtime_identity"]),
            "scope": EVALUATION_SCOPE,
            "status": EVALUATION_MARKER_STATUS,
        }
    )
    expected_marker_bytes = _pretty(expected_marker)
    if (
        type(marker) is not dict
        or set(marker) != {"file_sha256", "relative_path", "size_bytes"}
        or type(marker.get("file_sha256")) is not str
        or _SHA256.fullmatch(marker["file_sha256"]) is None
        or type(marker.get("size_bytes")) is not int
        or marker["size_bytes"] <= 0
        or marker.get("relative_path")
        != EvaluationPaths.production().marker.relative_to(PROJECT_ROOT).as_posix()
        or marker.get("file_sha256") != _sha256_bytes(expected_marker_bytes)
        or marker.get("size_bytes") != len(expected_marker_bytes)
        or (
            expected_marker_reference is not None
            and _canonical(marker) != _canonical(expected_marker_reference)
        )
    ):
        raise ToolFailBenchRiskAwareHoldoutError("evaluation marker reference differs")
    records = value["records"]
    if (
        type(records) is not list
        or len(records) != EXPECTED_ROWS
        or value["records_sha256"] != _sha256_bytes(_canonical(records))
    ):
        raise ToolFailBenchRiskAwareHoldoutError("evaluation record inventory differs")
    for row, record in zip(context.rows, records, strict=True):
        _validate_evaluation_record(record, row)
    expected_metrics = compute_routing_metrics(records)
    if _canonical(value["metrics"]) != _canonical(expected_metrics):
        raise ToolFailBenchRiskAwareHoldoutError("evaluation metric algebra differs")


def _build_evaluation_evidence(
    *, report: Mapping[str, Any], report_path: Path,
) -> dict[str, Any]:
    value = _with_semantic(
        {
            "anchors": dict(report["anchors"]),
            "boundaries": dict(report["boundaries"]),
            "evidence_version": 1,
            "execution": dict(report["execution"]),
            "local_report": _file_reference(report_path, root=PROJECT_ROOT),
            "metrics": report["metrics"],
            "result_report_semantic_sha256": report["semantic_sha256"],
            "risk_policy": dict(report["risk_policy"]),
            "routers": dict(report["routers"]),
            "row_count": EXPECTED_ROWS,
            "scope": EVALUATION_EVIDENCE_SCOPE,
            "status": "complete",
        }
    )
    _scan_tracked(value)
    return value


def _validate_evaluation_evidence(
    value: Mapping[str, Any], *, report: Mapping[str, Any], report_path: Path,
) -> None:
    expected = _build_evaluation_evidence(report=report, report_path=report_path)
    if (
        type(value) is not dict
        or _canonical(value) != _canonical(expected)
        or value.get("semantic_sha256") != _semantic(value)
    ):
        raise ToolFailBenchRiskAwareHoldoutError("evaluation evidence differs")
    _scan_tracked(value)


def _verify_evaluation_final(
    paths: EvaluationPaths,
    *,
    context: EvaluationContext,
    require_evidence: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    state = inspect_evaluation_state(paths)
    if state == "start":
        raise ToolFailBenchRiskAwareHoldoutError("evaluation final is absent")
    report = _load_json(paths.final_report, "evaluation report")
    validate_evaluation_report(report, context=context)
    evidence: dict[str, Any] | None = None
    if paths.evidence.exists():
        evidence = _load_json(paths.evidence, "evaluation evidence")
        _validate_evaluation_evidence(
            evidence, report=report, report_path=paths.final_report
        )
    elif require_evidence:
        raise ToolFailBenchRiskAwareHoldoutError("evaluation evidence is absent")
    return report, evidence


def _evaluation_summary(
    *, action: str, replay: bool, metric: bool,
) -> TransactionSummary:
    path = EvaluationPaths.production().evidence
    evidence = _load_json(path, "evaluation evidence") if path.exists() else None
    return TransactionSummary(
        action=action,
        row_count=EXPECTED_ROWS,
        completed_shards=20,
        model_loaded=False,
        generation_performed=False,
        feature_forward_performed=False,
        prediction_replay_performed=replay,
        metric_computed=metric,
        tool_execution_performed=False,
        evidence_file_sha256=_sha256_file(path) if evidence is not None else None,
        evidence_semantic_sha256=evidence.get("semantic_sha256") if evidence is not None else None,
    )


def _start_evaluation(context: EvaluationContext) -> TransactionSummary:
    paths = EvaluationPaths.production()
    marker, marker_reference = _begin_evaluation_attempt(context, paths)
    outcome = _fatal_warning(
        "risk-aware holdout evaluation", lambda: run_evaluation_numeric(context)
    )
    _assert_evaluation_context_unchanged(context)
    report = _build_evaluation_report(
        context=context, outcome=outcome, marker_reference=marker_reference
    )
    _atomic_call("_write_exclusive", paths.candidate_report, _pretty(report), root=paths.root)
    if _canonical(_load_json(paths.marker, "evaluation marker")) != _canonical(marker):
        raise ToolFailBenchRiskAwareHoldoutError("evaluation marker changed")
    validate_evaluation_report(
        report, context=context, expected_marker_reference=marker_reference
    )
    report_reference_path = paths.candidate_report
    # Build the final-path reference before the directory rename.
    evidence = _build_evaluation_evidence(
        report=report, report_path=report_reference_path
    )
    evidence["local_report"]["relative_path"] = paths.final_report.relative_to(PROJECT_ROOT).as_posix()
    evidence["semantic_sha256"] = _semantic(evidence)
    _scan_tracked(evidence)
    paths.marker.unlink()
    _atomic_call("_fsync_directory", paths.candidate)
    _atomic_call("_rename_directory_no_replace", paths.candidate, paths.final)
    expected_evidence = _build_evaluation_evidence(
        report=report, report_path=paths.final_report
    )
    if _canonical(evidence) != _canonical(expected_evidence):
        raise ToolFailBenchRiskAwareHoldoutError("evaluation evidence prevalidation differs")
    _atomic_call("_write_no_clobber", paths.evidence, _pretty(evidence), root=paths.root)
    _verify_evaluation_final(paths, context=context, require_evidence=True)
    return _evaluation_summary(action="evaluation-run", replay=True, metric=True)


def _finalize_evaluation_evidence(
    context: EvaluationContext, paths: EvaluationPaths,
) -> TransactionSummary:
    report, evidence = _verify_evaluation_final(
        paths, context=context, require_evidence=False
    )
    if evidence is not None:
        return _evaluation_summary(action="evaluation-skip", replay=False, metric=False)
    value = _build_evaluation_evidence(report=report, report_path=paths.final_report)
    _atomic_call("_write_no_clobber", paths.evidence, _pretty(value), root=paths.root)
    _verify_evaluation_final(paths, context=context, require_evidence=True)
    return _evaluation_summary(
        action="evaluation-finalize-evidence", replay=False, metric=False
    )


def run_production_evaluation(
    context: EvaluationContext | None = None,
) -> TransactionSummary:
    active = context or verify_evaluation_context(require_clean=True)
    if type(active._authorization) is not _EvaluationAuthorization:
        raise ToolFailBenchRiskAwareHoldoutError("evaluation context is unauthorized")
    paths = EvaluationPaths.production()
    action = inspect_evaluation_state(paths)
    if action == "start":
        return _start_evaluation(active)
    if action == "finalize_evidence":
        return _finalize_evaluation_evidence(active, paths)
    _verify_evaluation_final(paths, context=active, require_evidence=True)
    return _evaluation_summary(action="evaluation-skip", replay=False, metric=False)


def verify_production_evaluation() -> TransactionSummary:
    context = verify_evaluation_context(require_clean=False)
    paths = EvaluationPaths.production()
    if inspect_evaluation_state(paths) != "skip":
        raise ToolFailBenchRiskAwareHoldoutError("complete evaluation is required")
    _verify_evaluation_final(paths, context=context, require_evidence=True)
    return _evaluation_summary(action="evaluation-verified", replay=False, metric=False)


def strict_replay_production_evaluation() -> TransactionSummary:
    context = verify_evaluation_context(require_clean=False)
    paths = EvaluationPaths.production()
    if inspect_evaluation_state(paths) != "skip":
        raise ToolFailBenchRiskAwareHoldoutError("complete evaluation is required")
    report, _ = _verify_evaluation_final(paths, context=context, require_evidence=True)
    outcome = _fatal_warning(
        "risk-aware holdout strict replay", lambda: run_evaluation_numeric(context)
    )
    if (
        _canonical(outcome["records"]) != _canonical(report["records"])
        or _canonical(outcome["metrics"]) != _canonical(report["metrics"])
    ):
        raise ToolFailBenchRiskAwareHoldoutError("strict evaluation replay differs")
    return _evaluation_summary(
        action="evaluation-strict-replay", replay=True, metric=True
    )


def public_error_types() -> tuple[type[BaseException], ...]:
    return (
        ToolFailBenchRiskAwareHoldoutError,
        holdout_contract.ToolFailBenchRiskAwareHoldoutContractError,
        _original().ToolFailBenchRoutingPilotError,
    )
