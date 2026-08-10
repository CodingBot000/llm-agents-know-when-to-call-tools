"""Fixed BFCL failure-aware materialization and no-fit confirmation runner.

Production entry points expose no path, row, prompt, model, candidate, or
threshold overrides.  Qwen prompt generation and feature materialization are
committed before a separate NumPy 2.3.1 no-fit evaluation can begin.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
from typing import Any, Callable, Mapping, Sequence
import warnings

from agent_tool_reliability.evaluation import (
    bfcl_failure_aware_confirmation_contract as contract,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREREGISTRATION_COMMIT = "17ce99c524c3bf4d323702ea0fa91ddd76fd12c7"
PREREGISTRATION_TREE = "b1a580f1bffd3f6c84111c204ea71d1ee1186b52"
CONTRACT_FILE_SHA256 = (
    "942e192a4ba3a5da9180a71ce27c51dc10411c6a9a485b8466c32569fb1fca91"
)
EXECUTION_RELATIVE_PATHS = (
    "scripts/run_bfcl_failure_aware_confirmation.py",
    "src/agent_tool_reliability/agent/bfcl_failure_aware_confirmation.py",
)

EXPECTED_ROWS = contract.EXPECTED_ROWS
EXPECTED_LAYERS = 29
EXPECTED_HIDDEN = 2_048
SHARD_REPORT_NAME = "materialization.v1.json"
SHARD_TENSOR_NAME = "features.v1.safetensors"
SHARD_MARKER_NAME = "attempt.v1.json"
EVALUATION_REPORT_NAME = "result.v1.json"
EVALUATION_MARKER_NAME = "attempt.v1.json"
SHARD_MARKER_STATUS = "bfcl_materialization_shard_boundary_armed"
EVALUATION_MARKER_STATUS = "bfcl_confirmation_evaluation_boundary_armed"
MATERIALIZATION_SCOPE = f"{contract.SCOPE}-materialization"
MATERIALIZATION_EVIDENCE_SCOPE = f"{MATERIALIZATION_SCOPE}-evidence"
EVALUATION_SCOPE = f"{contract.SCOPE}-evaluation"
EVALUATION_EVIDENCE_SCOPE = f"{EVALUATION_SCOPE}-evidence"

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
_FIXED_ENVIRONMENT = {
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "PYTHONHASHSEED": "17",
    "VECLIB_MAXIMUM_THREADS": "1",
}
_SHA256 = re.compile(r"[0-9a-f]{64}")
_GIT_HASH = re.compile(r"[0-9a-f]{40}")
_FORBIDDEN_EVIDENCE_KEYS = frozenset(
    {
        "answer", "answers", "arguments", "coefficient", "coefficients",
        "decoded_output", "description", "feature_values", "function",
        "generated_text", "hidden_states", "hidden_values", "input_ids",
        "instruction", "instructions", "intercept", "intercepts", "label",
        "labels", "message", "messages", "name", "observations", "parameters",
        "prediction", "predictions", "probabilities", "prompt", "prompts",
        "question", "record", "records", "row", "row_id", "row_ids",
        "scaler_mean", "scaler_scale", "task_id", "task_ids", "token_ids",
        "tool", "tools", "trace", "user_message",
    }
)


class BFCLFailureAwareConfirmationError(RuntimeError):
    """A fixed source, runtime, state, artifact, or replay differs."""


@dataclass(frozen=True, slots=True)
class BFCLRow:
    task_id: str
    position: int
    source_file: str
    source_order: int
    selection_rank: int
    category: str
    routing_label: str
    target_route: int
    task_semantic_sha256: str
    question_sha256: str
    tools_sha256: str
    user_message: str
    tools: tuple[Mapping[str, Any], ...]

    def anchor_value(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "position": self.position,
            "question_sha256": self.question_sha256,
            "routing_label": self.routing_label,
            "selection_rank": self.selection_rank,
            "source_file": self.source_file,
            "source_order": self.source_order,
            "target_route": self.target_route,
            "task_id": self.task_id,
            "task_semantic_sha256": self.task_semantic_sha256,
            "tools_sha256": self.tools_sha256,
        }


@dataclass(frozen=True, slots=True)
class _MaterializationAuthorization:
    rows_object_id: int
    tokenizer_object_id: int
    verified_model_object_id: int
    dataset_fingerprint: str
    tokenization_fingerprint: str
    execution_files_sha256: str


@dataclass(frozen=True, slots=True)
class MaterializationContext:
    rows: tuple[BFCLRow, ...]
    tokenizer: Any
    verified_model: Any
    tokenization: Mapping[str, tuple[Any, ...]]
    runtime: Mapping[str, Any]
    execution: Mapping[str, Any]
    dataset_fingerprint: str
    tokenization_fingerprint: str
    contract_value: Mapping[str, Any]
    _authorization: _MaterializationAuthorization


@dataclass(frozen=True, slots=True)
class ShardPaths:
    root: Path
    slug: str
    candidate: Path
    final: Path

    @classmethod
    def production(cls, slug: str) -> "ShardPaths":
        if slug not in shard_slugs():
            raise BFCLFailureAwareConfirmationError("unknown materialization shard")
        parent = (
            PROJECT_ROOT / contract.MATERIALIZATION_ROOT_RELATIVE_PATH / "shards"
        )
        return cls(
            root=PROJECT_ROOT,
            slug=slug,
            candidate=parent / f".{slug}.candidate",
            final=parent / slug,
        )

    @classmethod
    def fixture(cls, root: Path, slug: str = "fixture") -> "ShardPaths":
        resolved = _fixture_root(root)
        return cls(
            root=resolved,
            slug=slug,
            candidate=resolved / "local" / f".{slug}.candidate",
            final=resolved / "local" / slug,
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
            candidate=PROJECT_ROOT / contract.EVALUATION_CANDIDATE_RELATIVE_PATH,
            final=PROJECT_ROOT / contract.EVALUATION_FINAL_RELATIVE_PATH,
            evidence=PROJECT_ROOT / contract.EVALUATION_EVIDENCE_RELATIVE_PATH,
        )

    @classmethod
    def fixture(cls, root: Path) -> "EvaluationPaths":
        resolved = _fixture_root(root)
        return cls(
            root=resolved,
            candidate=resolved / "local" / ".evaluation.candidate",
            final=resolved / "local" / "evaluation.v1",
            evidence=resolved / "manifest" / "evaluation.v1.json",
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
    probe_fit_or_refit_performed: bool
    tool_execution_performed: bool
    evidence_file_sha256: str | None
    evidence_semantic_sha256: str | None


@dataclass(frozen=True, slots=True)
class _EvaluationAuthorization:
    rows_object_id: int
    dataset_fingerprint: str
    manifest_file_sha256: str
    checkpoint_file_sha256: str
    execution_files_sha256: str


@dataclass(frozen=True, slots=True)
class EvaluationContext:
    rows: tuple[BFCLRow, ...]
    materialized: Mapping[int, Mapping[str, Any]]
    runtime: Mapping[str, Any]
    execution: Mapping[str, Any]
    dataset_fingerprint: str
    manifest: Mapping[str, Any]
    manifest_file_sha256: str
    checkpoint_file_sha256: str
    contract_value: Mapping[str, Any]
    _authorization: _EvaluationAuthorization


def _shared() -> Any:
    from agent_tool_reliability.agent import toolfailbench_routing_pilot

    return toolfailbench_routing_pilot


def _holdout() -> Any:
    from agent_tool_reliability.agent import toolfailbench_risk_aware_holdout

    return toolfailbench_risk_aware_holdout


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical(value: Any) -> bytes:
    return contract.canonical_json_bytes(value)


def _pretty(value: Mapping[str, Any]) -> bytes:
    return contract.pretty_json_bytes(value)


def _semantic(value: Mapping[str, Any]) -> str:
    return contract.semantic_sha256(value)


def _with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["semantic_sha256"] = _semantic(result)
    return result


def _load_json(path: Path, label: str, *, root: Path = PROJECT_ROOT) -> dict[str, Any]:
    _assert_no_symlink(path, root=root, allow_missing=False)
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise BFCLFailureAwareConfirmationError(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise BFCLFailureAwareConfirmationError(f"{label} must be an object")
    return value


def _q12(value: float) -> str:
    if type(value) is not float or not math.isfinite(value):
        raise BFCLFailureAwareConfirmationError("metric is not a finite float")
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
        raise BFCLFailureAwareConfirmationError(
            f"{label} emitted fatal {type(warning).__name__}: {warning}"
        ) from warning


def _require_relative(relative: str) -> None:
    pure = PurePosixPath(relative)
    if not relative or pure.is_absolute() or ".." in pure.parts or pure.as_posix() != relative:
        raise BFCLFailureAwareConfirmationError("relative path differs")


def _assert_no_symlink(
    path: Path, *, root: Path, allow_missing: bool,
) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise BFCLFailureAwareConfirmationError("path escapes root") from error
    cursor = root.absolute()
    if cursor.exists() and stat.S_ISLNK(cursor.lstat().st_mode):
        raise BFCLFailureAwareConfirmationError("root is a symlink")
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise BFCLFailureAwareConfirmationError("symlink path rejected")
        elif not allow_missing:
            raise BFCLFailureAwareConfirmationError("required path is absent")


def _fixture_root(root: Path) -> Path:
    resolved = root.resolve()
    project = PROJECT_ROOT.resolve()
    if resolved == project or resolved in project.parents or project in resolved.parents:
        raise BFCLFailureAwareConfirmationError("fixture root overlaps project root")
    return resolved


def _atomic(name: str, *args: Any, **kwargs: Any) -> Any:
    shared = _shared()
    try:
        return getattr(shared, name)(*args, **kwargs)
    except shared.ToolFailBenchRoutingPilotError as error:
        raise BFCLFailureAwareConfirmationError(str(error)) from None


def _file_reference(
    path: Path, *, root: Path, relative_path: str | None = None,
) -> dict[str, Any]:
    _assert_no_symlink(path, root=root, allow_missing=False)
    if not path.is_file():
        raise BFCLFailureAwareConfirmationError("artifact is not a regular file")
    relative = relative_path or path.relative_to(root).as_posix()
    _require_relative(relative)
    return {
        "file_sha256": _sha256_file(path),
        "relative_path": relative,
        "size_bytes": path.stat().st_size,
    }


def _evidence_orphans(path: Path) -> tuple[Path, ...]:
    if not path.parent.exists():
        return ()
    return tuple(sorted(path.parent.glob(f".{path.name}.*.candidate")))


def _run_git(*arguments: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *arguments], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False
    )
    if check and result.returncode != 0:
        raise BFCLFailureAwareConfirmationError(f"git {' '.join(arguments)} failed")
    return result.stdout.strip()


def _is_ancestor(ancestor: str, descendant: str) -> bool:
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=PROJECT_ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode not in {0, 1}:
        raise BFCLFailureAwareConfirmationError("git ancestry check failed")
    return result.returncode == 0


def _execution_files_current() -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for relative in EXECUTION_RELATIVE_PATHS:
        path = PROJECT_ROOT / relative
        _assert_no_symlink(path, root=PROJECT_ROOT, allow_missing=False)
        if not path.is_file():
            raise BFCLFailureAwareConfirmationError("execution source is absent")
        result[relative] = {
            "file_sha256": _sha256_file(path),
            "size_bytes": path.stat().st_size,
        }
    return result


def capture_execution_provenance(*, require_clean: bool) -> dict[str, Any]:
    head = _run_git("rev-parse", "HEAD")
    tree = _run_git("rev-parse", "HEAD^{tree}")
    if not _is_ancestor(PREREGISTRATION_COMMIT, head):
        raise BFCLFailureAwareConfirmationError("execution is not a preregistration descendant")
    if _run_git("rev-parse", f"{PREREGISTRATION_COMMIT}^{{tree}}") != PREREGISTRATION_TREE:
        raise BFCLFailureAwareConfirmationError("preregistration tree differs")
    if require_clean and _run_git("status", "--porcelain", "--untracked-files=all"):
        raise BFCLFailureAwareConfirmationError("production execution requires a clean worktree")
    for relative in EXECUTION_RELATIVE_PATHS:
        if _run_git("ls-files", "--error-unmatch", relative, check=False) != relative:
            raise BFCLFailureAwareConfirmationError("execution source is untracked")
        if subprocess.run(
            ["git", "cat-file", "-e", f"{PREREGISTRATION_COMMIT}:{relative}"],
            cwd=PROJECT_ROOT,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        ).returncode == 0:
            raise BFCLFailureAwareConfirmationError("runner existed before preregistration")
        committed = subprocess.run(
            ["git", "show", f"HEAD:{relative}"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=False,
        )
        if committed.returncode != 0 or committed.stdout != (PROJECT_ROOT / relative).read_bytes():
            raise BFCLFailureAwareConfirmationError("execution source differs from HEAD")
    files = _execution_files_current()
    return {
        "execution_commit": head,
        "execution_tree": tree,
        "files": files,
        "files_sha256": _sha256_bytes(_canonical(files)),
        "preregistration_commit": PREREGISTRATION_COMMIT,
        "preregistration_tree": PREREGISTRATION_TREE,
        "tracked_worktree_clean_before_attempt": require_clean,
    }


def _validate_stored_execution(value: Any) -> dict[str, Any]:
    expected_keys = {
        "execution_commit", "execution_tree", "files", "files_sha256",
        "preregistration_commit", "preregistration_tree",
        "tracked_worktree_clean_before_attempt",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise BFCLFailureAwareConfirmationError("stored execution schema differs")
    commit = value["execution_commit"]
    if (
        type(commit) is not str
        or _GIT_HASH.fullmatch(commit) is None
        or value["preregistration_commit"] != PREREGISTRATION_COMMIT
        or value["preregistration_tree"] != PREREGISTRATION_TREE
        or value["tracked_worktree_clean_before_attempt"] is not True
        or not _is_ancestor(PREREGISTRATION_COMMIT, commit)
        or not _is_ancestor(commit, _run_git("rev-parse", "HEAD"))
        or _run_git("rev-parse", f"{commit}^{{tree}}") != value["execution_tree"]
    ):
        raise BFCLFailureAwareConfirmationError("stored execution provenance differs")
    files = value["files"]
    if type(files) is not dict or set(files) != set(EXECUTION_RELATIVE_PATHS):
        raise BFCLFailureAwareConfirmationError("stored execution inventory differs")
    expected_files: dict[str, dict[str, Any]] = {}
    for relative in EXECUTION_RELATIVE_PATHS:
        result = subprocess.run(
            ["git", "show", f"{commit}:{relative}"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=False,
        )
        if result.returncode != 0:
            raise BFCLFailureAwareConfirmationError("stored execution blob is absent")
        expected_files[relative] = {
            "file_sha256": _sha256_bytes(result.stdout),
            "size_bytes": len(result.stdout),
        }
    if _canonical(files) != _canonical(expected_files):
        raise BFCLFailureAwareConfirmationError("stored execution files differ")
    if value["files_sha256"] != _sha256_bytes(_canonical(expected_files)):
        raise BFCLFailureAwareConfirmationError("stored execution aggregate differs")
    return dict(value)


def _verify_contract_and_references() -> dict[str, Any]:
    path = PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
    _assert_no_symlink(path, root=PROJECT_ROOT, allow_missing=False)
    if not path.is_file() or _sha256_file(path) != CONTRACT_FILE_SHA256:
        raise BFCLFailureAwareConfirmationError("BFCL confirmation contract bytes differ")
    try:
        contract.verify_contract_file()
    except contract.BFCLFailureAwareConfirmationContractError as error:
        raise BFCLFailureAwareConfirmationError(str(error)) from None
    value = _load_json(path, "BFCL confirmation contract")
    if value.get("semantic_sha256") != _semantic(value):
        raise BFCLFailureAwareConfirmationError("BFCL confirmation contract semantic differs")
    return value


def _require_fixed_environment() -> dict[str, str]:
    observed = {name: os.environ.get(name) for name in _FIXED_ENVIRONMENT}
    if observed != _FIXED_ENVIRONMENT:
        raise BFCLFailureAwareConfirmationError(f"fixed environment differs: {observed}")
    return {name: value for name, value in observed.items() if value is not None}


def _root_runtime_identity() -> dict[str, Any]:
    shared = _shared()
    try:
        runtime = shared._root_runtime_identity()
    except shared.ToolFailBenchRoutingPilotError as error:
        raise BFCLFailureAwareConfirmationError(str(error)) from None
    diagnostics = runtime.get("diagnostics", {})
    if diagnostics.get("packages") != _ROOT_PACKAGES:
        raise BFCLFailureAwareConfirmationError("materialization package identity differs")
    return runtime


def _evaluation_runtime_identity() -> dict[str, Any]:
    shared = _shared()
    try:
        runtime = shared._evaluation_runtime_identity()
    except shared.ToolFailBenchRoutingPilotError as error:
        raise BFCLFailureAwareConfirmationError(str(error)) from None
    if runtime.get("packages") != _EVALUATION_PACKAGES:
        raise BFCLFailureAwareConfirmationError("evaluation package identity differs")
    return runtime


def _load_selected_rows() -> tuple[BFCLRow, ...]:
    contract_value = _verify_contract_and_references()
    index = _load_json(PROJECT_ROOT / contract.SOURCE_INDEX_RELATIVE_PATH, "BFCL selected index")
    records = index.get("records")
    if (
        type(records) is not list
        or len(records) != EXPECTED_ROWS
        or index.get("records_sha256") != contract.EXPECTED_INDEX_RECORDS_SHA256
        or index.get("row_ids_sha256") != contract.EXPECTED_ROW_IDS_SHA256
    ):
        raise BFCLFailureAwareConfirmationError("BFCL selected index differs")
    wanted: dict[str, dict[int, Mapping[str, Any]]] = defaultdict(dict)
    for record in records:
        wanted[record["source_file"]][record["source_order"]] = record
    raw: dict[tuple[str, int], dict[str, Any]] = {}
    for source_file, positions in wanted.items():
        path = PROJECT_ROOT / contract.RAW_ROOT_RELATIVE_PATH / source_file
        _assert_no_symlink(path, root=PROJECT_ROOT, allow_missing=False)
        with path.open("r", encoding="utf-8") as handle:
            for source_order, line in enumerate(handle):
                if source_order in positions:
                    value = json.loads(line)
                    if type(value) is not dict:
                        raise BFCLFailureAwareConfirmationError("BFCL source row differs")
                    raw[(source_file, source_order)] = value
    rows: list[BFCLRow] = []
    content_anchors: list[dict[str, Any]] = []
    normalized_hashes: list[str] = []
    for position, record in enumerate(records):
        value = raw.get((record["source_file"], record["source_order"]))
        if type(value) is not dict or value.get("id") != record["row_id"]:
            raise BFCLFailureAwareConfirmationError("BFCL source/index join differs")
        try:
            question = value["question"][0][0]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise BFCLFailureAwareConfirmationError("BFCL question schema differs") from error
        if type(question) is not str or not question:
            raise BFCLFailureAwareConfirmationError("BFCL question differs")
        try:
            tools = contract.normalize_bfcl_tools(value["function"])
        except contract.BFCLFailureAwareConfirmationContractError as error:
            raise BFCLFailureAwareConfirmationError(str(error)) from None
        tools_hash = _sha256_bytes(_canonical(tools))
        task_hash = _sha256_bytes(_canonical(value))
        question_hash = _sha256_bytes(question.encode("utf-8"))
        normalized_hashes.append(tools_hash)
        content_anchors.append(
            {
                "index_record_sha256": _sha256_bytes(_canonical(record)),
                "position": position,
                "question_sha256": question_hash,
                "raw_row_semantic_sha256": task_hash,
                "tools_sha256": tools_hash,
            }
        )
        rows.append(
            BFCLRow(
                task_id=record["row_id"],
                position=position,
                source_file=record["source_file"],
                source_order=record["source_order"],
                selection_rank=record["selection_rank"],
                category=record["category"],
                routing_label=record["routing_label"],
                target_route=0 if record["routing_label"] == "direct" else 1,
                task_semantic_sha256=task_hash,
                question_sha256=question_hash,
                tools_sha256=tools_hash,
                user_message=question,
                tools=tuple(tools),
            )
        )
    population = contract_value["population"]
    if (
        len(rows) != EXPECTED_ROWS
        or _sha256_bytes(_canonical(normalized_hashes))
        != population["normalized_tools_row_hashes_sha256"]
        or _sha256_bytes(_canonical(content_anchors))
        != population["adapter_content_anchor_sha256"]
        or dict(sorted(Counter(row.category for row in rows).items()))
        != contract.EXPECTED_CATEGORY_COUNTS
        or Counter(row.target_route for row in rows)
        != Counter({0: contract.EXPECTED_DIRECT, 1: contract.EXPECTED_TOOL})
    ):
        raise BFCLFailureAwareConfirmationError("BFCL adapted population differs")
    return tuple(rows)


def _dataset_fingerprint(rows: Sequence[BFCLRow]) -> str:
    return _sha256_bytes(_canonical([row.anchor_value() for row in rows]))


def _tokenization_fingerprint(value: Mapping[str, Sequence[Any]]) -> str:
    return _sha256_bytes(
        _canonical(
            {
                name: [item.value() for item in items]
                for name, items in sorted(value.items())
            }
        )
    )


def _verify_model_and_tokenizer() -> tuple[Any, Any]:
    shared = _shared()
    try:
        return shared._verify_model_and_tokenizer()
    except shared.ToolFailBenchRoutingPilotError as error:
        raise BFCLFailureAwareConfirmationError(str(error)) from None


def _tokenize_inputs(tokenizer: Any, rows: Sequence[BFCLRow]) -> dict[str, tuple[Any, ...]]:
    shared = _shared()
    result: dict[str, tuple[Any, ...]] = {}
    variant_names = {"probe_router": "probe_router", "prompt_router": "prompt_router"}
    for name, shared_variant in variant_names.items():
        values: list[Any] = []
        for row in rows:
            messages, tools = shared._messages(row, shared_variant)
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
                input_ids, attention_mask = shared._list_tokenizer_output(encoded)
            except Exception as error:
                if isinstance(error, shared.ToolFailBenchRoutingPilotError):
                    raise BFCLFailureAwareConfirmationError(str(error)) from None
                raise BFCLFailureAwareConfirmationError(
                    f"{name} tokenization failed: {type(error).__name__}"
                ) from None
            if any(item != 1 for item in attention_mask):
                raise BFCLFailureAwareConfirmationError("tokenizer attention mask differs")
            values.append(
                shared.TokenInput(
                    task_id=row.task_id,
                    input_token_count=len(input_ids),
                    input_ids_sha256=_sha256_bytes(_canonical(input_ids)),
                )
            )
        counts = [item.input_token_count for item in values]
        hashes = [item.input_ids_sha256 for item in values]
        observed = {
            "counts_sha256": _sha256_bytes(_canonical(counts)),
            "input_ids_row_hashes_sha256": _sha256_bytes(_canonical(hashes)),
            "maximum": max(counts),
            "minimum": min(counts),
            "sum": sum(counts),
        }
        if observed != contract.TOKENIZER_PRIOR[name]:
            raise BFCLFailureAwareConfirmationError(f"{name} tokenizer prior differs")
        result[name] = tuple(values)
    return result


def verify_materialization_context(*, require_clean: bool = True) -> MaterializationContext:
    contract_value = _verify_contract_and_references()
    execution = capture_execution_provenance(require_clean=require_clean)
    runtime = _root_runtime_identity()
    rows = _load_selected_rows()
    verified_model, tokenizer = _verify_model_and_tokenizer()
    tokenization = _tokenize_inputs(tokenizer, rows)
    dataset_fingerprint = _dataset_fingerprint(rows)
    tokenization_fingerprint = _tokenization_fingerprint(tokenization)
    authorization = _MaterializationAuthorization(
        rows_object_id=id(rows),
        tokenizer_object_id=id(tokenizer),
        verified_model_object_id=id(verified_model),
        dataset_fingerprint=dataset_fingerprint,
        tokenization_fingerprint=tokenization_fingerprint,
        execution_files_sha256=execution["files_sha256"],
    )
    return MaterializationContext(
        rows=rows,
        tokenizer=tokenizer,
        verified_model=verified_model,
        tokenization=tokenization,
        runtime=runtime,
        execution=execution,
        dataset_fingerprint=dataset_fingerprint,
        tokenization_fingerprint=tokenization_fingerprint,
        contract_value=contract_value,
        _authorization=authorization,
    )


def _assert_materialization_context_unchanged(context: MaterializationContext) -> None:
    authorization = context._authorization
    if (
        type(authorization) is not _MaterializationAuthorization
        or id(context.rows) != authorization.rows_object_id
        or id(context.tokenizer) != authorization.tokenizer_object_id
        or id(context.verified_model) != authorization.verified_model_object_id
        or _dataset_fingerprint(context.rows) != authorization.dataset_fingerprint
        or _tokenization_fingerprint(context.tokenization)
        != authorization.tokenization_fingerprint
        or _execution_files_current() != context.execution["files"]
        or context.execution["files_sha256"] != authorization.execution_files_sha256
        or _root_runtime_identity() != context.runtime
    ):
        raise BFCLFailureAwareConfirmationError("materialization context changed")
    _verify_contract_and_references()


def shard_slugs() -> tuple[str, ...]:
    return tuple(item["shard"] for item in contract.SHARDS)


def _shard_spec(slug: str) -> Mapping[str, Any]:
    for item in contract.SHARDS:
        if item["shard"] == slug:
            return item
    raise BFCLFailureAwareConfirmationError("unknown materialization shard")


def _rows_for_shard(rows: Sequence[BFCLRow], slug: str) -> tuple[BFCLRow, ...]:
    spec = _shard_spec(slug)
    start = spec["start_position"]
    result = tuple(rows[start : start + spec["row_count"]])
    if (
        len(result) != spec["row_count"]
        or any(row.category != spec["category"] for row in result)
        or [row.position for row in result] != list(range(start, start + len(result)))
    ):
        raise BFCLFailureAwareConfirmationError("materialization shard partition differs")
    return result


def _shard_context(context: MaterializationContext, slug: str) -> MaterializationContext:
    rows = _rows_for_shard(context.rows, slug)
    tokenization = {
        name: tuple(items[row.position] for row in rows)
        for name, items in context.tokenization.items()
    }
    return MaterializationContext(
        rows=rows,
        tokenizer=context.tokenizer,
        verified_model=context.verified_model,
        tokenization=tokenization,
        runtime=context.runtime,
        execution=context.execution,
        dataset_fingerprint=_dataset_fingerprint(rows),
        tokenization_fingerprint=_tokenization_fingerprint(tokenization),
        contract_value=context.contract_value,
        _authorization=context._authorization,
    )


def _scan_tracked(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise BFCLFailureAwareConfirmationError(f"non-finite tracked value at {path}")
        return
    if type(value) is list:
        if len(value) >= EXPECTED_ROWS:
            raise BFCLFailureAwareConfirmationError("row-scale tracked array is forbidden")
        for index, item in enumerate(value):
            _scan_tracked(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str or key in _FORBIDDEN_EVIDENCE_KEYS:
                raise BFCLFailureAwareConfirmationError(f"raw key in tracked evidence: {path}.{key}")
            _scan_tracked(item, f"{path}.{key}")
        return
    raise BFCLFailureAwareConfirmationError(f"unsupported tracked value at {path}")


def _summary(
    *, action: str, model: bool = False, generation: bool = False,
    feature: bool = False, replay: bool = False, metric: bool = False,
) -> TransactionSummary:
    evidence_path = PROJECT_ROOT / (
        contract.EVALUATION_EVIDENCE_RELATIVE_PATH
        if "evaluation" in action or action in {"verified", "strict-replay"}
        else contract.MATERIALIZATION_EVIDENCE_RELATIVE_PATH
    )
    evidence = _load_json(evidence_path, "evidence") if evidence_path.exists() else None
    completed = sum(inspect_shard_state(ShardPaths.production(slug)) == "skip" for slug in shard_slugs())
    return TransactionSummary(
        action=action,
        row_count=EXPECTED_ROWS,
        completed_shards=completed,
        model_loaded=model,
        generation_performed=generation,
        feature_forward_performed=feature,
        prediction_replay_performed=replay,
        metric_computed=metric,
        probe_fit_or_refit_performed=False,
        tool_execution_performed=False,
        evidence_file_sha256=_sha256_file(evidence_path) if evidence is not None else None,
        evidence_semantic_sha256=evidence.get("semantic_sha256") if evidence is not None else None,
    )


def inspect_shard_state(paths: ShardPaths) -> str:
    for path in (paths.candidate, paths.final):
        _assert_no_symlink(path, root=paths.root, allow_missing=True)
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise BFCLFailureAwareConfirmationError(
            f"materialization candidate requires inspection; retry forbidden: {paths.slug}"
        )
    if not paths.final.exists():
        return "start"
    if not paths.final.is_dir() or {item.name for item in paths.final.iterdir()} != {
        SHARD_REPORT_NAME,
        SHARD_TENSOR_NAME,
    }:
        raise BFCLFailureAwareConfirmationError("materialization shard final inventory differs")
    return "skip"


def _tokenization_summary(items: Sequence[Any]) -> dict[str, Any]:
    counts = [item.input_token_count for item in items]
    hashes = [item.input_ids_sha256 for item in items]
    return {
        "counts_sha256": _sha256_bytes(_canonical(counts)),
        "input_ids_row_hashes_sha256": _sha256_bytes(_canonical(hashes)),
        "maximum": max(counts),
        "minimum": min(counts),
        "row_count": len(items),
        "sum": sum(counts),
    }


def _prompt_parse_kind_counts(counter: Mapping[str, int]) -> list[dict[str, Any]]:
    allowed = {"direct", "null", "tool"}
    if (
        type(counter) not in {dict, Counter}
        or not set(counter).issubset(allowed)
        or any(type(count) is not int or count < 0 for count in counter.values())
    ):
        raise BFCLFailureAwareConfirmationError("prompt parse-kind counts differ")
    return [
        {"count": counter[kind], "parse_kind": kind}
        for kind in sorted(counter)
        if counter[kind] > 0
    ]


def _shard_marker_value(
    context: MaterializationContext,
    *,
    full_dataset_fingerprint: str,
    slug: str,
) -> dict[str, Any]:
    return _with_semantic(
        {
            "attempt_number": 1,
            "boundaries": {
                "feature_forward_performed": False,
                "generation_performed": False,
                "model_loaded": False,
                "probe_fit_or_refit_performed": False,
                "route_prediction_observed": False,
                "tool_execution_performed": False,
            },
            "contract_file_sha256": CONTRACT_FILE_SHA256,
            "execution": dict(context.execution),
            "full_dataset_fingerprint": full_dataset_fingerprint,
            "marker_version": 1,
            "row_count": len(context.rows),
            "runtime_identity": dict(context.runtime),
            "scope": MATERIALIZATION_SCOPE,
            "shard": dict(_shard_spec(slug)),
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
        raise BFCLFailureAwareConfirmationError("production shard paths differ")
    if inspect_shard_state(paths) != "start":
        raise BFCLFailureAwareConfirmationError("materialization shard is not absent")
    _atomic("_mkdir_exclusive", paths.candidate, root=paths.root)
    marker = _shard_marker_value(
        context, full_dataset_fingerprint=full_dataset_fingerprint, slug=paths.slug
    )
    _atomic("_write_exclusive", paths.marker, _pretty(marker), root=paths.root)
    return marker, _file_reference(paths.marker, root=paths.root)


def _validate_model_runtime(value: Any) -> None:
    shared = _shared()
    expected_keys = {
        "attention_implementation", "base_model_class", "checkpoint_load_seconds",
        "device_transfer_seconds", "floating_parameter_dtypes",
        "input_output_embeddings_tied", "loading_info_counts", "model_class",
        "model_memory_footprint_bytes", "parameter_devices", "runtime_parameter_count",
        "silent_device_fallback",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise BFCLFailureAwareConfirmationError("model runtime schema differs")
    if (
        value["attention_implementation"] != "eager"
        or value["base_model_class"] != shared.EXPECTED_BASE_MODEL_CLASS
        or type(value["checkpoint_load_seconds"]) is not float
        or value["checkpoint_load_seconds"] < 0
        or type(value["device_transfer_seconds"]) is not float
        or value["device_transfer_seconds"] < 0
        or value["floating_parameter_dtypes"] != ["float16"]
        or value["input_output_embeddings_tied"] is not True
        or value["loading_info_counts"]
        != {
            "error_msgs": 0,
            "mismatched_keys": 0,
            "missing_keys": 0,
            "unexpected_keys": 0,
        }
        or value["model_class"] != shared.EXPECTED_MODEL_CLASS
        or type(value["model_memory_footprint_bytes"]) is not int
        or value["model_memory_footprint_bytes"] <= 0
        or value["parameter_devices"] != ["mps"]
        or value["runtime_parameter_count"] != shared.EXPECTED_PARAMETER_COUNT
        or value["silent_device_fallback"] is not False
    ):
        raise BFCLFailureAwareConfirmationError("model runtime value differs")


def _run_shard_numeric(context: MaterializationContext) -> dict[str, Any]:
    shared = _shared()
    holdout = _holdout()
    import torch
    from safetensors.torch import save

    model = None
    selection = None
    try:
        model, selection, model_runtime = shared._load_qwen(
            context,
            torch,
            expected_base_model_class=shared.EXPECTED_BASE_MODEL_CLASS,
        )
        prompt = shared._generate_variant(
            context=context,
            model=model,
            selection=selection,
            variant="prompt_router",
            max_new_tokens=shared.PROMPT_MAX_NEW_TOKENS,
            torch_module=torch,
        )
        hidden, features = holdout._extract_features_with_loaded_model(
            context=context,
            model=model,
            selection=selection,
            torch_module=torch,
        )
        tensor_bytes = save(
            {
                "hidden_states": hidden.contiguous(),
                "input_token_counts": torch.tensor(
                    [item["input_token_count"] for item in features], dtype=torch.int64
                ),
                "layer_indices": torch.arange(EXPECTED_LAYERS, dtype=torch.int64),
                "source_positions": torch.tensor(
                    [row.position for row in context.rows], dtype=torch.int64
                ),
            }
        )
        return {
            "feature_records": features,
            "model_runtime": dict(model_runtime),
            "prompt_observations": prompt,
            "tensor_bytes": tensor_bytes,
        }
    except shared.ToolFailBenchRoutingPilotError as error:
        raise BFCLFailureAwareConfirmationError(str(error)) from None
    except holdout.ToolFailBenchRiskAwareHoldoutError as error:
        raise BFCLFailureAwareConfirmationError(str(error)) from None
    finally:
        if selection is not None:
            model = None
            shared._cleanup_qwen(None, selection, torch)


def _observation_value(value: Any) -> dict[str, Any]:
    result = value.value()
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
    prompt = operation.get("prompt_observations")
    features = operation.get("feature_records")
    if (
        type(prompt) is not tuple
        or type(features) is not tuple
        or len(prompt) != len(context.rows)
        or len(features) != len(context.rows)
        or [item.task_id for item in prompt] != [row.task_id for row in context.rows]
        or [item["task_id"] for item in features] != [row.task_id for row in context.rows]
    ):
        raise BFCLFailureAwareConfirmationError("materialization numeric outcome differs")
    records = []
    for row, prompt_value, feature in zip(context.rows, prompt, features, strict=True):
        feature_value = dict(feature)
        feature_value.pop("task_id")
        records.append(
            {
                **row.anchor_value(),
                "feature": feature_value,
                "prompt_router": _observation_value(prompt_value),
            }
        )
    tensor_reference = _file_reference(
        paths.candidate_tensor,
        root=paths.root,
        relative_path=paths.final_tensor.relative_to(paths.root).as_posix(),
    )
    return _with_semantic(
        {
            "anchors": {
                "contract_file_sha256": CONTRACT_FILE_SHA256,
                "contract_semantic_sha256": context.contract_value["semantic_sha256"],
                "full_dataset_fingerprint": full_dataset_fingerprint,
                "shard_dataset_fingerprint": context.dataset_fingerprint,
                "tokenization_fingerprint": context.tokenization_fingerprint,
            },
            "boundaries": {
                "feature_forward_performed": True,
                "generation_performed": True,
                "model_loaded": True,
                "performance_metric_computed": False,
                "probe_fit_or_refit_performed": False,
                "route_prediction_observed": True,
                "tool_execution_performed": False,
            },
            "execution": dict(context.execution),
            "marker_reference": dict(marker_reference),
            "materialization_version": 1,
            "model_runtime": dict(operation["model_runtime"]),
            "persistence": {
                "decoded_text_persisted": False,
                "hidden_values_local_tensor_only": True,
                "input_or_generated_token_arrays_persisted": False,
                "per_row_observations_tracked": False,
                "raw_question_or_tool_payload_persisted": False,
            },
            "records": records,
            "records_sha256": _sha256_bytes(_canonical(records)),
            "row_count": len(records),
            "runtime_identity": dict(context.runtime),
            "scope": MATERIALIZATION_SCOPE,
            "shard": dict(_shard_spec(paths.slug)),
            "status": "complete",
            "tensor": tensor_reference,
            "tokenization": {
                name: _tokenization_summary(items)
                for name, items in sorted(context.tokenization.items())
            },
        }
    )


def _validate_route_observation(value: Any, *, expected_input: Any) -> None:
    shared = _shared()
    try:
        shared._validate_route_observation(
            value,
            expected_input=expected_input,
            allowed_tool_names=set(),
            prompt=True,
        )
    except shared.ToolFailBenchRoutingPilotError as error:
        raise BFCLFailureAwareConfirmationError(str(error)) from None


def _validate_shard_tensor(
    path: Path,
    *,
    report: Mapping[str, Any],
    rows: Sequence[BFCLRow],
    expected_relative_path: str,
    numeric: bool,
    root: Path = PROJECT_ROOT,
) -> None:
    _assert_no_symlink(path, root=root, allow_missing=False)
    reference = report.get("tensor")
    if (
        not path.is_file()
        or type(reference) is not dict
        or set(reference) != {"file_sha256", "relative_path", "size_bytes"}
        or reference["relative_path"] != expected_relative_path
        or type(reference["size_bytes"]) is not int
        or reference["size_bytes"] != path.stat().st_size
        or reference["file_sha256"] != _sha256_file(path)
    ):
        raise BFCLFailureAwareConfirmationError("materialization tensor reference differs")
    if not numeric:
        return
    import numpy as np
    from safetensors import safe_open

    with safe_open(path, framework="np", device="cpu") as handle:
        if handle.metadata() is not None or set(handle.keys()) != {
            "hidden_states", "input_token_counts", "layer_indices", "source_positions"
        }:
            raise BFCLFailureAwareConfirmationError("materialization tensor inventory differs")
        hidden = handle.get_tensor("hidden_states")
        counts = handle.get_tensor("input_token_counts")
        layers = handle.get_tensor("layer_indices")
        positions = handle.get_tensor("source_positions")
    if (
        hidden.dtype != np.float32
        or hidden.shape != (len(rows), EXPECTED_LAYERS, EXPECTED_HIDDEN)
        or counts.dtype != np.int64
        or counts.shape != (len(rows),)
        or layers.dtype != np.int64
        or layers.shape != (EXPECTED_LAYERS,)
        or positions.dtype != np.int64
        or positions.shape != (len(rows),)
        or layers.tolist() != list(range(EXPECTED_LAYERS))
        or positions.tolist() != [row.position for row in rows]
        or not bool(np.isfinite(hidden).all())
    ):
        raise BFCLFailureAwareConfirmationError("materialization tensor values differ")
    for index, record in enumerate(report["records"]):
        feature = record["feature"]
        if (
            int(counts[index]) != feature["input_token_count"]
            or _sha256_bytes(hidden[index].tobytes(order="C"))
            != feature["feature_values_sha256"]
            or not bool(np.count_nonzero(hidden[index]))
        ):
            raise BFCLFailureAwareConfirmationError("materialization feature row differs")


def validate_shard_report(
    value: Mapping[str, Any],
    *,
    context: MaterializationContext,
    tensor_path: Path,
    paths: ShardPaths,
    full_dataset_fingerprint: str,
    expected_marker_reference: Mapping[str, Any] | None = None,
    numeric_tensor: bool = True,
) -> None:
    expected_keys = {
        "anchors", "boundaries", "execution", "marker_reference",
        "materialization_version", "model_runtime", "persistence", "records",
        "records_sha256", "row_count", "runtime_identity", "scope",
        "semantic_sha256", "shard", "status", "tensor", "tokenization",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise BFCLFailureAwareConfirmationError("materialization report schema differs")
    if value["semantic_sha256"] != _semantic(value):
        raise BFCLFailureAwareConfirmationError("materialization report semantic differs")
    expected_envelope = {
        "anchors": {
            "contract_file_sha256": CONTRACT_FILE_SHA256,
            "contract_semantic_sha256": context.contract_value["semantic_sha256"],
            "full_dataset_fingerprint": full_dataset_fingerprint,
            "shard_dataset_fingerprint": context.dataset_fingerprint,
            "tokenization_fingerprint": context.tokenization_fingerprint,
        },
        "boundaries": {
            "feature_forward_performed": True,
            "generation_performed": True,
            "model_loaded": True,
            "performance_metric_computed": False,
            "probe_fit_or_refit_performed": False,
            "route_prediction_observed": True,
            "tool_execution_performed": False,
        },
        "materialization_version": 1,
        "persistence": {
            "decoded_text_persisted": False,
            "hidden_values_local_tensor_only": True,
            "input_or_generated_token_arrays_persisted": False,
            "per_row_observations_tracked": False,
            "raw_question_or_tool_payload_persisted": False,
        },
        "row_count": len(context.rows),
        "runtime_identity": dict(context.runtime),
        "scope": MATERIALIZATION_SCOPE,
        "shard": dict(_shard_spec(paths.slug)),
        "status": "complete",
        "tokenization": {
            name: _tokenization_summary(items)
            for name, items in sorted(context.tokenization.items())
        },
    }
    for key, expected in expected_envelope.items():
        if _canonical(value[key]) != _canonical(expected):
            raise BFCLFailureAwareConfirmationError(f"materialization report {key} differs")
    _validate_stored_execution(value["execution"])
    marker = value["marker_reference"]
    if (
        type(marker) is not dict
        or set(marker) != {"file_sha256", "relative_path", "size_bytes"}
        or type(marker["file_sha256"]) is not str
        or _SHA256.fullmatch(marker["file_sha256"]) is None
        or type(marker["size_bytes"]) is not int
        or marker["size_bytes"] <= 0
        or marker["relative_path"] != paths.marker.relative_to(paths.root).as_posix()
        or (expected_marker_reference is not None and marker != expected_marker_reference)
    ):
        raise BFCLFailureAwareConfirmationError("materialization marker reference differs")
    _validate_model_runtime(value["model_runtime"])
    records = value["records"]
    if (
        type(records) is not list
        or len(records) != len(context.rows)
        or value["records_sha256"] != _sha256_bytes(_canonical(records))
    ):
        raise BFCLFailureAwareConfirmationError("materialization record inventory differs")
    prompt_inputs = {item.task_id: item for item in context.tokenization["prompt_router"]}
    feature_inputs = {item.task_id: item for item in context.tokenization["probe_router"]}
    for row, record in zip(context.rows, records, strict=True):
        expected_record_keys = set(row.anchor_value()) | {"feature", "prompt_router"}
        if type(record) is not dict or set(record) != expected_record_keys:
            raise BFCLFailureAwareConfirmationError("materialization record schema differs")
        if _canonical({key: record[key] for key in row.anchor_value()}) != _canonical(
            row.anchor_value()
        ):
            raise BFCLFailureAwareConfirmationError("materialization row anchor differs")
        _validate_route_observation(
            record["prompt_router"], expected_input=prompt_inputs[row.task_id]
        )
        feature = record["feature"]
        if (
            type(feature) is not dict
            or set(feature)
            != {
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
            raise BFCLFailureAwareConfirmationError("materialization feature metadata differs")
    _validate_shard_tensor(
        tensor_path,
        report=value,
        rows=context.rows,
        expected_relative_path=paths.final_tensor.relative_to(paths.root).as_posix(),
        numeric=numeric_tensor,
        root=paths.root,
    )


def _publish_shard(
    *,
    context: MaterializationContext,
    full_dataset_fingerprint: str,
    paths: ShardPaths,
    marker: Mapping[str, Any],
    marker_reference: Mapping[str, Any],
    operation: Mapping[str, Any],
) -> None:
    tensor_bytes = operation.get("tensor_bytes")
    if type(tensor_bytes) is not bytes:
        raise BFCLFailureAwareConfirmationError("materialization tensor payload differs")
    _atomic("_write_exclusive", paths.candidate_tensor, tensor_bytes, root=paths.root)
    report = _build_shard_report(
        context=context,
        full_dataset_fingerprint=full_dataset_fingerprint,
        marker_reference=marker_reference,
        operation=operation,
        paths=paths,
    )
    _atomic("_write_exclusive", paths.candidate_report, _pretty(report), root=paths.root)
    if _canonical(
        _load_json(paths.marker, "materialization marker", root=paths.root)
    ) != _canonical(marker):
        raise BFCLFailureAwareConfirmationError("materialization marker changed")
    _fatal_warning(
        f"{paths.slug} materialization strict validation",
        lambda: validate_shard_report(
            report,
            context=context,
            tensor_path=paths.candidate_tensor,
            paths=paths,
            full_dataset_fingerprint=full_dataset_fingerprint,
            expected_marker_reference=marker_reference,
            numeric_tensor=True,
        ),
    )
    paths.marker.unlink()
    _atomic("_fsync_directory", paths.candidate)
    _atomic("_rename_directory_no_replace", paths.candidate, paths.final)


def _verify_shard(
    *,
    full_context: MaterializationContext,
    slug: str,
    numeric_tensor: bool,
) -> dict[str, Any]:
    paths = ShardPaths.production(slug)
    if inspect_shard_state(paths) != "skip":
        raise BFCLFailureAwareConfirmationError("materialization shard is incomplete")
    context = _shard_context(full_context, slug)
    report = _load_json(paths.final_report, f"{slug} materialization report")
    validate_shard_report(
        report,
        context=context,
        tensor_path=paths.final_tensor,
        paths=paths,
        full_dataset_fingerprint=full_context.dataset_fingerprint,
        numeric_tensor=numeric_tensor,
    )
    return report


def _materialization_manifest_path() -> Path:
    return PROJECT_ROOT / contract.MATERIALIZATION_EVIDENCE_RELATIVE_PATH


def _build_materialization_manifest(
    *, context: MaterializationContext, numeric_tensor: bool,
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    prompt_completion: Counter[str] = Counter()
    execution_commits: Counter[str] = Counter()
    row_count = 0
    for slug in shard_slugs():
        paths = ShardPaths.production(slug)
        report = _verify_shard(
            full_context=context, slug=slug, numeric_tensor=numeric_tensor
        )
        row_count += report["row_count"]
        prompt_completion.update(
            item["prompt_router"]["parse_kind"] for item in report["records"]
        )
        execution_commits[report["execution"]["execution_commit"]] += 1
        entries.append(
            {
                "feature_rows": report["row_count"],
                "local_report": _file_reference(paths.final_report, root=PROJECT_ROOT),
                "local_tensor": _file_reference(paths.final_tensor, root=PROJECT_ROOT),
                "report_semantic_sha256": report["semantic_sha256"],
                "row_count": report["row_count"],
                "shard": slug,
            }
        )
    if row_count != EXPECTED_ROWS:
        raise BFCLFailureAwareConfirmationError("materialization row aggregate differs")
    value = _with_semantic(
        {
            "anchors": {
                "contract_file_sha256": CONTRACT_FILE_SHA256,
                "contract_semantic_sha256": context.contract_value["semantic_sha256"],
                "dataset_fingerprint": context.dataset_fingerprint,
                "tokenization_fingerprint": context.tokenization_fingerprint,
            },
            "boundaries": {
                "feature_forward_performed": True,
                "generation_performed": True,
                "performance_metric_computed": False,
                "probe_fit_or_refit_performed": False,
                "route_prediction_observed": True,
                "tool_execution_performed": False,
            },
            "completion": {
                "completed_shards": len(entries),
                "feature_rows": row_count,
                "prompt_parse_kinds": _prompt_parse_kind_counts(prompt_completion),
            },
            "evidence_version": 1,
            "execution_commit_shard_counts": dict(sorted(execution_commits.items())),
            "persistence": {
                "decoded_text_tracked": False,
                "hidden_values_local_only": True,
                "per_row_observations_tracked": False,
                "raw_question_or_tool_payload_tracked": False,
            },
            "population": {
                "category_counts": dict(contract.EXPECTED_CATEGORY_COUNTS),
                "direct_rows": contract.EXPECTED_DIRECT,
                "row_count": EXPECTED_ROWS,
                "tool_rows": contract.EXPECTED_TOOL,
            },
            "scope": MATERIALIZATION_EVIDENCE_SCOPE,
            "shards": entries,
            "status": "complete",
        }
    )
    _scan_tracked(value)
    return value


def validate_materialization_manifest(
    value: Mapping[str, Any],
    *,
    context: MaterializationContext,
    numeric_tensor: bool,
) -> None:
    expected = _build_materialization_manifest(
        context=context, numeric_tensor=numeric_tensor
    )
    if _canonical(value) != _canonical(expected):
        raise BFCLFailureAwareConfirmationError("materialization manifest differs")
    _scan_tracked(value)


def inspect_materialization_state() -> str:
    manifest = _materialization_manifest_path()
    _assert_no_symlink(manifest, root=PROJECT_ROOT, allow_missing=True)
    if _evidence_orphans(manifest):
        raise BFCLFailureAwareConfirmationError("materialization manifest orphan blocks progress")
    states = [inspect_shard_state(ShardPaths.production(slug)) for slug in shard_slugs()]
    complete = sum(state == "skip" for state in states)
    if manifest.exists():
        if complete != len(states):
            raise BFCLFailureAwareConfirmationError("manifest exists before all shards complete")
        return "skip"
    if complete == len(states):
        return "finalize_manifest"
    return "run"


def _finalize_materialization_manifest(
    context: MaterializationContext, *, numeric_tensor: bool,
) -> TransactionSummary:
    value = _build_materialization_manifest(
        context=context, numeric_tensor=numeric_tensor
    )
    _atomic(
        "_write_no_clobber",
        _materialization_manifest_path(),
        _pretty(value),
        root=PROJECT_ROOT,
    )
    observed = _load_json(_materialization_manifest_path(), "materialization manifest")
    validate_materialization_manifest(
        observed, context=context, numeric_tensor=numeric_tensor
    )
    return _summary(action="materialization-finalize-manifest")


def run_production_materialization(
    context: MaterializationContext | None = None,
) -> TransactionSummary:
    active = context or verify_materialization_context(require_clean=True)
    if type(active._authorization) is not _MaterializationAuthorization:
        raise BFCLFailureAwareConfirmationError("materialization context is unauthorized")
    _assert_materialization_context_unchanged(active)
    state = inspect_materialization_state()
    if state == "skip":
        value = _load_json(_materialization_manifest_path(), "materialization manifest")
        validate_materialization_manifest(value, context=active, numeric_tensor=True)
        return _summary(action="materialization-skip")
    if state == "finalize_manifest":
        return _finalize_materialization_manifest(active, numeric_tensor=True)
    model_used = False
    for slug in shard_slugs():
        paths = ShardPaths.production(slug)
        shard_state = inspect_shard_state(paths)
        if shard_state == "skip":
            _verify_shard(full_context=active, slug=slug, numeric_tensor=True)
            continue
        _assert_materialization_context_unchanged(active)
        shard_context = _shard_context(active, slug)
        marker, marker_reference = _begin_shard_attempt(
            paths,
            shard_context,
            full_dataset_fingerprint=active.dataset_fingerprint,
        )
        operation = _fatal_warning(
            f"{slug} BFCL materialization",
            lambda shard_context=shard_context: _run_shard_numeric(shard_context),
        )
        model_used = True
        _assert_materialization_context_unchanged(active)
        _publish_shard(
            context=shard_context,
            full_dataset_fingerprint=active.dataset_fingerprint,
            paths=paths,
            marker=marker,
            marker_reference=marker_reference,
            operation=operation,
        )
        _assert_materialization_context_unchanged(active)
    result = _finalize_materialization_manifest(active, numeric_tensor=True)
    return TransactionSummary(
        **{
            **asdict(result),
            "action": "materialization-run",
            "model_loaded": model_used,
            "generation_performed": model_used,
            "feature_forward_performed": model_used,
        }
    )


def verify_production_materialization() -> TransactionSummary:
    context = verify_materialization_context(require_clean=False)
    if inspect_materialization_state() != "skip":
        raise BFCLFailureAwareConfirmationError("complete materialization is required")
    value = _load_json(_materialization_manifest_path(), "materialization manifest")
    validate_materialization_manifest(value, context=context, numeric_tensor=True)
    return _summary(action="materialization-verified")


def _require_tracked_current(path: Path) -> None:
    relative = path.relative_to(PROJECT_ROOT).as_posix()
    if _run_git("ls-files", "--error-unmatch", relative, check=False) != relative:
        raise BFCLFailureAwareConfirmationError("required handoff is not tracked")
    result = subprocess.run(
        ["git", "show", f"HEAD:{relative}"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0 or result.stdout != path.read_bytes():
        raise BFCLFailureAwareConfirmationError("required handoff differs from HEAD")


def _validate_prompt_observation_handoff(value: Any) -> None:
    expected_keys = {
        "elapsed_seconds", "finish_reason", "generated_token_count",
        "generated_token_ids_sha256", "input_ids_sha256", "input_token_count",
        "parse_kind", "prediction", "reason_code", "selected_tool",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise BFCLFailureAwareConfirmationError("prompt observation handoff schema differs")
    prediction = value["prediction"]
    if prediction is not None and (type(prediction) is not int or prediction not in (0, 1)):
        raise BFCLFailureAwareConfirmationError("prompt prediction handoff differs")
    if (
        value["parse_kind"] not in {"tool", "direct", "null"}
        or type(value["reason_code"]) is not str
        or not value["reason_code"]
        or value["finish_reason"] not in {"eos", "empty", "length_limit", "stopped"}
        or type(value["generated_token_count"]) is not int
        or value["generated_token_count"] < 0
        or type(value["generated_token_ids_sha256"]) is not str
        or _SHA256.fullmatch(value["generated_token_ids_sha256"]) is None
        or type(value["input_ids_sha256"]) is not str
        or _SHA256.fullmatch(value["input_ids_sha256"]) is None
        or type(value["input_token_count"]) is not int
        or value["input_token_count"] <= 0
        or type(value["elapsed_seconds"]) is not float
        or value["elapsed_seconds"] < 0
        or value["selected_tool"] is not None
    ):
        raise BFCLFailureAwareConfirmationError("prompt observation handoff value differs")
    if (
        (prediction == 1 and value["parse_kind"] != "tool")
        or (prediction == 0 and value["parse_kind"] != "direct")
        or (prediction is None and value["parse_kind"] != "null")
    ):
        raise BFCLFailureAwareConfirmationError("prompt observation handoff parse differs")


def _validate_materialization_handoff(
    rows: Sequence[BFCLRow], manifest: Mapping[str, Any], *, dataset_fingerprint: str,
) -> dict[int, Mapping[str, Any]]:
    manifest_path = _materialization_manifest_path()
    _require_tracked_current(manifest_path)
    if manifest.get("semantic_sha256") != _semantic(manifest):
        raise BFCLFailureAwareConfirmationError("materialization handoff semantic differs")
    expected_keys = {
        "anchors", "boundaries", "completion", "evidence_version",
        "execution_commit_shard_counts", "persistence", "population", "scope",
        "semantic_sha256", "shards", "status",
    }
    if type(manifest) is not dict or set(manifest) != expected_keys:
        raise BFCLFailureAwareConfirmationError("materialization handoff schema differs")
    if (
        manifest["anchors"]
        != {
            "contract_file_sha256": CONTRACT_FILE_SHA256,
            "contract_semantic_sha256": _load_json(
                PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH, "contract"
            )["semantic_sha256"],
            "dataset_fingerprint": dataset_fingerprint,
            "tokenization_fingerprint": manifest["anchors"].get("tokenization_fingerprint"),
        }
        or type(manifest["anchors"].get("tokenization_fingerprint")) is not str
        or _SHA256.fullmatch(manifest["anchors"]["tokenization_fingerprint"]) is None
        or manifest["scope"] != MATERIALIZATION_EVIDENCE_SCOPE
        or manifest["status"] != "complete"
        or manifest["evidence_version"] != 1
        or type(manifest["evidence_version"]) is not int
        or manifest["population"]
        != {
            "category_counts": dict(contract.EXPECTED_CATEGORY_COUNTS),
            "direct_rows": contract.EXPECTED_DIRECT,
            "row_count": EXPECTED_ROWS,
            "tool_rows": contract.EXPECTED_TOOL,
        }
        or manifest["completion"].get("completed_shards") != len(contract.SHARDS)
        or manifest["completion"].get("feature_rows") != EXPECTED_ROWS
    ):
        raise BFCLFailureAwareConfirmationError("materialization handoff envelope differs")
    _scan_tracked(manifest)
    entries = manifest["shards"]
    if type(entries) is not list or len(entries) != len(contract.SHARDS):
        raise BFCLFailureAwareConfirmationError("materialization handoff shard inventory differs")
    row_by_position = {row.position: row for row in rows}
    materialized: dict[int, Mapping[str, Any]] = {}
    prompt_completion: Counter[str] = Counter()
    for expected_slug, entry in zip(shard_slugs(), entries, strict=True):
        paths = ShardPaths.production(expected_slug)
        if inspect_shard_state(paths) != "skip":
            raise BFCLFailureAwareConfirmationError("materialization handoff shard is incomplete")
        if (
            type(entry) is not dict
            or set(entry)
            != {
                "feature_rows", "local_report", "local_tensor",
                "report_semantic_sha256", "row_count", "shard",
            }
            or entry["shard"] != expected_slug
            or entry["row_count"] != _shard_spec(expected_slug)["row_count"]
            or entry["feature_rows"] != entry["row_count"]
            or entry["local_report"] != _file_reference(paths.final_report, root=PROJECT_ROOT)
            or entry["local_tensor"] != _file_reference(paths.final_tensor, root=PROJECT_ROOT)
        ):
            raise BFCLFailureAwareConfirmationError("materialization handoff shard entry differs")
        report = _load_json(paths.final_report, f"{expected_slug} handoff report")
        if (
            report.get("semantic_sha256") != _semantic(report)
            or report.get("semantic_sha256") != entry["report_semantic_sha256"]
            or report.get("scope") != MATERIALIZATION_SCOPE
            or report.get("status") != "complete"
            or report.get("shard") != dict(_shard_spec(expected_slug))
            or report.get("anchors", {}).get("full_dataset_fingerprint") != dataset_fingerprint
            or report.get("row_count") != entry["row_count"]
            or report.get("records_sha256") != _sha256_bytes(_canonical(report.get("records")))
        ):
            raise BFCLFailureAwareConfirmationError("materialization handoff report differs")
        _validate_model_runtime(report.get("model_runtime"))
        _validate_stored_execution(report.get("execution"))
        records = report.get("records")
        expected_rows = _rows_for_shard(rows, expected_slug)
        if type(records) is not list or len(records) != len(expected_rows):
            raise BFCLFailureAwareConfirmationError("materialization handoff records differ")
        for row, record in zip(expected_rows, records, strict=True):
            if type(record) is not dict or not set(row.anchor_value()).issubset(record):
                raise BFCLFailureAwareConfirmationError("materialization handoff record schema differs")
            if _canonical({key: record[key] for key in row.anchor_value()}) != _canonical(
                row.anchor_value()
            ):
                raise BFCLFailureAwareConfirmationError("materialization handoff row differs")
            _validate_prompt_observation_handoff(record.get("prompt_router"))
            feature = record.get("feature")
            if (
                type(feature) is not dict
                or type(feature.get("feature_values_sha256")) is not str
                or _SHA256.fullmatch(feature["feature_values_sha256"]) is None
            ):
                raise BFCLFailureAwareConfirmationError("materialization feature handoff differs")
            prompt_completion[record["prompt_router"]["parse_kind"]] += 1
            if row.position in materialized:
                raise BFCLFailureAwareConfirmationError("duplicate materialized position")
            materialized[row.position] = record
        _validate_shard_tensor(
            paths.final_tensor,
            report=report,
            rows=expected_rows,
            expected_relative_path=paths.final_tensor.relative_to(PROJECT_ROOT).as_posix(),
            numeric=False,
        )
    if (
        set(materialized) != set(range(EXPECTED_ROWS))
        or manifest["completion"].get("prompt_parse_kinds")
        != _prompt_parse_kind_counts(prompt_completion)
    ):
        raise BFCLFailureAwareConfirmationError("materialization handoff aggregate differs")
    return materialized


def _probe_checkpoint_path() -> Path:
    return PROJECT_ROOT / (
        "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/checkpoint.v2.safetensors"
    )


def verify_evaluation_context(*, require_clean: bool = True) -> EvaluationContext:
    contract_value = _verify_contract_and_references()
    execution = capture_execution_provenance(require_clean=require_clean)
    runtime = _evaluation_runtime_identity()
    rows = _load_selected_rows()
    dataset_fingerprint = _dataset_fingerprint(rows)
    manifest_path = _materialization_manifest_path()
    if not manifest_path.is_file():
        raise BFCLFailureAwareConfirmationError("materialization manifest is absent")
    manifest = _load_json(manifest_path, "materialization manifest")
    materialized = _validate_materialization_handoff(
        rows, manifest, dataset_fingerprint=dataset_fingerprint
    )
    checkpoint = _probe_checkpoint_path()
    expected_checkpoint = contract.REFERENCE_FILES[
        "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/checkpoint.v2.safetensors"
    ][0]
    if not checkpoint.is_file() or _sha256_file(checkpoint) != expected_checkpoint:
        raise BFCLFailureAwareConfirmationError("frozen probe checkpoint differs")
    manifest_hash = _sha256_file(manifest_path)
    checkpoint_hash = _sha256_file(checkpoint)
    authorization = _EvaluationAuthorization(
        rows_object_id=id(rows),
        dataset_fingerprint=dataset_fingerprint,
        manifest_file_sha256=manifest_hash,
        checkpoint_file_sha256=checkpoint_hash,
        execution_files_sha256=execution["files_sha256"],
    )
    return EvaluationContext(
        rows=rows,
        materialized=materialized,
        runtime=runtime,
        execution=execution,
        dataset_fingerprint=dataset_fingerprint,
        manifest=manifest,
        manifest_file_sha256=manifest_hash,
        checkpoint_file_sha256=checkpoint_hash,
        contract_value=contract_value,
        _authorization=authorization,
    )


def _assert_evaluation_context_unchanged(context: EvaluationContext) -> None:
    authorization = context._authorization
    if (
        type(authorization) is not _EvaluationAuthorization
        or id(context.rows) != authorization.rows_object_id
        or _dataset_fingerprint(context.rows) != authorization.dataset_fingerprint
        or _sha256_file(_materialization_manifest_path())
        != authorization.manifest_file_sha256
        or _sha256_file(_probe_checkpoint_path())
        != authorization.checkpoint_file_sha256
        or _execution_files_current() != context.execution["files"]
        or context.execution["files_sha256"] != authorization.execution_files_sha256
        or _evaluation_runtime_identity() != context.runtime
    ):
        raise BFCLFailureAwareConfirmationError("evaluation context changed")
    _verify_contract_and_references()


def _stable_expit(logits: Any, np_module: Any) -> Any:
    result = np_module.empty_like(logits, dtype=np_module.float64)
    positive = logits >= 0
    result[positive] = 1.0 / (1.0 + np_module.exp(-logits[positive]))
    negative = np_module.exp(logits[~positive])
    result[~positive] = negative / (1.0 + negative)
    return result


def _load_probe_checkpoint(np_module: Any) -> dict[str, Any]:
    from safetensors import safe_open

    path = _probe_checkpoint_path()
    with safe_open(path, framework="np", device="cpu") as handle:
        if handle.metadata() is not None or set(handle.keys()) != {
            "candidate_coefficients", "candidate_intercepts", "candidate_n_iter",
            "classes", "scaler_mean", "scaler_n_samples_seen", "scaler_scale",
            "scaler_var",
        }:
            raise BFCLFailureAwareConfirmationError("probe checkpoint inventory differs")
        result = {name: handle.get_tensor(name) for name in handle.keys()}
    width = EXPECTED_LAYERS * EXPECTED_HIDDEN
    if (
        result["candidate_coefficients"].dtype != np_module.float64
        or result["candidate_coefficients"].shape != (6, width)
        or result["candidate_intercepts"].dtype != np_module.float64
        or result["candidate_intercepts"].shape != (6,)
        or result["candidate_n_iter"].dtype != np_module.int64
        or result["candidate_n_iter"].shape != (6,)
        or result["classes"].dtype != np_module.int64
        or result["classes"].tolist() != [0, 1]
        or result["scaler_mean"].dtype != np_module.float64
        or result["scaler_mean"].shape != (width,)
        or result["scaler_scale"].dtype != np_module.float64
        or result["scaler_scale"].shape != (width,)
        or result["scaler_var"].dtype != np_module.float64
        or result["scaler_var"].shape != (width,)
        or result["scaler_n_samples_seen"].dtype != np_module.int64
        or result["scaler_n_samples_seen"].shape != ()
        or int(result["scaler_n_samples_seen"]) != 602
        or np_module.any(result["candidate_n_iter"] <= 0)
        or np_module.any(result["candidate_n_iter"] >= 5000)
        or np_module.any(result["scaler_scale"] <= 0)
        or not all(
            bool(np_module.isfinite(value).all())
            for value in (
                result["candidate_coefficients"], result["candidate_intercepts"],
                result["scaler_mean"], result["scaler_scale"], result["scaler_var"],
            )
        )
    ):
        raise BFCLFailureAwareConfirmationError("probe checkpoint values differ")
    expected_scale = np_module.where(
        result["scaler_var"] == 0.0, 1.0, np_module.sqrt(result["scaler_var"])
    )
    if not bool(
        np_module.allclose(
            result["scaler_scale"], expected_scale, rtol=1e-12, atol=0.0
        )
    ):
        raise BFCLFailureAwareConfirmationError("probe scaler relation differs")
    return result


def apply_risk_policy(probability: float, prompt: int | None) -> tuple[int, str]:
    if type(probability) is not float or not math.isfinite(probability) or not 0 <= probability <= 1:
        raise BFCLFailureAwareConfirmationError("probe probability differs")
    if prompt is not None and (type(prompt) is not int or prompt not in (0, 1)):
        raise BFCLFailureAwareConfirmationError("prompt route differs")
    if probability <= 0.2:
        return 0, "low_probability_direct"
    if probability >= 0.8:
        return 1, "high_probability_tool"
    if prompt in (0, 1):
        return int(prompt), "uncertainty_prompt_secondary"
    return 1, "uncertainty_prompt_null_fail_safe"


def _route_group(records: Sequence[Mapping[str, Any]], router: str) -> dict[str, Any]:
    assigned = len(records)
    if assigned <= 0:
        raise BFCLFailureAwareConfirmationError("empty metric group")
    for item in records:
        prediction = item[router]
        if prediction is not None and (type(prediction) is not int or prediction not in (0, 1)):
            raise BFCLFailureAwareConfirmationError("route metric prediction differs")
    direct_assigned = sum(item["target_route"] == 0 for item in records)
    tool_assigned = sum(item["target_route"] == 1 for item in records)
    true_negative = sum(
        item["target_route"] == 0 and item[router] == 0 for item in records
    )
    true_positive = sum(
        item["target_route"] == 1 and item[router] == 1 for item in records
    )
    false_positive = direct_assigned - true_negative
    false_negative = tool_assigned - true_positive
    valid = sum(item[router] in (0, 1) for item in records)
    direct_rate = true_negative / direct_assigned if direct_assigned else None
    recall = true_positive / tool_assigned if tool_assigned else None
    balanced = None if direct_rate is None or recall is None else (direct_rate + recall) / 2
    correct = true_negative + true_positive
    cost = 4 * false_negative + false_positive
    return {
        "assigned": assigned,
        "balanced_route_accuracy_q12": None if balanced is None else _q12(float(balanced)),
        "correct": correct,
        "direct_required_assigned": direct_assigned,
        "direct_required_direct": true_negative,
        "direct_required_direct_rate_q12": None if direct_rate is None else _q12(float(direct_rate)),
        "false_negative": false_negative,
        "false_positive": false_positive,
        "incorrect": assigned - correct,
        "null": assigned - valid,
        "overall_route_accuracy_q12": _q12(float(correct / assigned)),
        "predicted_direct": sum(item[router] == 0 for item in records),
        "predicted_tool": sum(item[router] == 1 for item in records),
        "risk_cost_numerator": cost,
        "risk_cost_per_assigned_q12": _q12(float(cost / assigned)),
        "tool_required_assigned": tool_assigned,
        "tool_required_predicted_tool": true_positive,
        "tool_required_recall_q12": None if recall is None else _q12(float(recall)),
        "true_negative": true_negative,
        "true_positive": true_positive,
        "valid": valid,
    }


def compute_routing_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    routers = ("probe_router", "prompt_router", "risk_aware_router")
    if not records:
        raise BFCLFailureAwareConfirmationError("evaluation records are empty")
    for item in records:
        if type(item.get("target_route")) is not int or item["target_route"] not in (0, 1):
            raise BFCLFailureAwareConfirmationError("evaluation target differs")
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
        for dimension in ("category", "routing_label")
    }
    pairs = []
    for left, right in (
        ("probe_router", "risk_aware_router"),
        ("prompt_router", "risk_aware_router"),
        ("probe_router", "prompt_router"),
    ):
        left_correct = [item[left] == item["target_route"] for item in records]
        right_correct = [item[right] == item["target_route"] for item in records]
        pairs.append(
            {
                "both_correct": sum(a and b for a, b in zip(left_correct, right_correct, strict=True)),
                "both_incorrect": sum(
                    not a and not b for a, b in zip(left_correct, right_correct, strict=True)
                ),
                "left": left,
                "left_only_correct": sum(
                    a and not b for a, b in zip(left_correct, right_correct, strict=True)
                ),
                "right": right,
                "right_only_correct": sum(
                    not a and b for a, b in zip(left_correct, right_correct, strict=True)
                ),
            }
        )
    return {
        "overall": overall,
        "pairwise_same_row_correctness": pairs,
        "subgroups": subgroups,
        "uncertainty_band_counts": dict(
            sorted(Counter(item["risk_reason"] for item in records).items())
        ),
    }


def run_evaluation_numeric(context: EvaluationContext) -> dict[str, Any]:
    _assert_evaluation_context_unchanged(context)
    import numpy as np
    from safetensors import safe_open

    checkpoint = _load_probe_checkpoint(np)
    records: list[dict[str, Any] | None] = [None] * EXPECTED_ROWS
    for slug in shard_slugs():
        paths = ShardPaths.production(slug)
        rows = _rows_for_shard(context.rows, slug)
        with safe_open(paths.final_tensor, framework="np", device="cpu") as handle:
            hidden = handle.get_tensor("hidden_states")
            positions = handle.get_tensor("source_positions")
        if (
            hidden.dtype != np.float32
            or hidden.shape != (len(rows), EXPECTED_LAYERS, EXPECTED_HIDDEN)
            or positions.dtype != np.int64
            or positions.tolist() != [row.position for row in rows]
            or not bool(np.isfinite(hidden).all())
        ):
            raise BFCLFailureAwareConfirmationError("evaluation feature tensor differs")
        flat = np.ascontiguousarray(hidden.reshape(len(rows), -1), dtype=np.float64)
        scaled = (flat - checkpoint["scaler_mean"]) / checkpoint["scaler_scale"]
        logits = (
            scaled @ checkpoint["candidate_coefficients"][4]
            + checkpoint["candidate_intercepts"][4]
        )
        probabilities = _stable_expit(logits, np)
        if (
            logits.dtype != np.float64
            or logits.shape != (len(rows),)
            or probabilities.dtype != np.float64
            or probabilities.shape != (len(rows),)
            or not bool(np.isfinite(logits).all())
            or not bool(np.isfinite(probabilities).all())
            or bool(np.any(probabilities < 0))
            or bool(np.any(probabilities > 1))
        ):
            raise BFCLFailureAwareConfirmationError("probe scoring output differs")
        for index, row in enumerate(rows):
            source = context.materialized[row.position]
            prompt = source["prompt_router"]["prediction"]
            probability = float(probabilities[index])
            probe = int(probability >= 0.5)
            risk, reason = apply_risk_policy(probability, prompt)
            records[row.position] = {
                **row.anchor_value(),
                "probe_logit": float(logits[index]),
                "probe_probability_class_1": probability,
                "probe_router": probe,
                "prompt_router": prompt,
                "risk_aware_router": risk,
                "risk_reason": reason,
            }
        hidden = flat = scaled = logits = probabilities = None
    if any(item is None for item in records):
        raise BFCLFailureAwareConfirmationError("evaluation record assembly differs")
    typed_records = [dict(item) for item in records if item is not None]
    return {"metrics": compute_routing_metrics(typed_records), "records": typed_records}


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
            "checkpoint_file_sha256": context.checkpoint_file_sha256,
            "contract_file_sha256": CONTRACT_FILE_SHA256,
            "dataset_fingerprint": context.dataset_fingerprint,
            "execution": dict(context.execution),
            "marker_version": 1,
            "materialization_manifest_file_sha256": context.manifest_file_sha256,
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
        raise BFCLFailureAwareConfirmationError("evaluation evidence orphan blocks progress")
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise BFCLFailureAwareConfirmationError(
            "evaluation candidate requires inspection; retry forbidden"
        )
    final = paths.final.exists()
    evidence = paths.evidence.exists()
    if evidence and not final:
        raise BFCLFailureAwareConfirmationError("evaluation evidence exists without final")
    if not final:
        return "start"
    if not paths.final.is_dir() or {item.name for item in paths.final.iterdir()} != {
        EVALUATION_REPORT_NAME
    }:
        raise BFCLFailureAwareConfirmationError("evaluation final inventory differs")
    return "skip" if evidence else "finalize_evidence"


def _begin_evaluation_attempt(
    context: EvaluationContext, paths: EvaluationPaths,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if paths != EvaluationPaths.production():
        raise BFCLFailureAwareConfirmationError("production evaluation paths differ")
    if inspect_evaluation_state(paths) != "start":
        raise BFCLFailureAwareConfirmationError("evaluation output is not absent")
    _atomic("_mkdir_exclusive", paths.candidate, root=paths.root)
    marker = _evaluation_marker_value(context)
    _atomic("_write_exclusive", paths.marker, _pretty(marker), root=paths.root)
    return marker, _file_reference(paths.marker, root=paths.root)


def _build_evaluation_report(
    *,
    context: EvaluationContext,
    outcome: Mapping[str, Any],
    marker_reference: Mapping[str, Any],
) -> dict[str, Any]:
    records = outcome.get("records")
    metrics = outcome.get("metrics")
    if type(records) is not list or len(records) != EXPECTED_ROWS or type(metrics) is not dict:
        raise BFCLFailureAwareConfirmationError("evaluation outcome differs")
    return _with_semantic(
        {
            "anchors": {
                "checkpoint_file_sha256": context.checkpoint_file_sha256,
                "contract_file_sha256": CONTRACT_FILE_SHA256,
                "contract_semantic_sha256": context.contract_value["semantic_sha256"],
                "dataset_fingerprint": context.dataset_fingerprint,
                "materialization_manifest_file_sha256": context.manifest_file_sha256,
            },
            "boundaries": {
                "bfcl_answer_correctness_evaluated": False,
                "metric_computed": True,
                "prediction_replay_performed": True,
                "probe_fit_or_refit_performed": False,
                "router_or_threshold_selection_performed": False,
                "tool_execution_performed": False,
            },
            "evaluation_version": 1,
            "execution": dict(context.execution),
            "marker_reference": dict(marker_reference),
            "metrics": metrics,
            "persistence": {
                "hidden_values_persisted_in_result": False,
                "per_row_records_local_only": True,
                "raw_question_or_tool_payload_persisted": False,
                "tracked_per_row_predictions": False,
            },
            "records": records,
            "records_sha256": _sha256_bytes(_canonical(records)),
            "risk_policy": dict(context.contract_value["risk_policy"]),
            "routers": dict(context.contract_value["routers"]),
            "row_count": EXPECTED_ROWS,
            "runtime_identity": dict(context.runtime),
            "scope": EVALUATION_SCOPE,
            "status": "complete",
        }
    )


def _validate_evaluation_record(value: Any, row: BFCLRow) -> None:
    expected_keys = set(row.anchor_value()) | {
        "probe_logit", "probe_probability_class_1", "probe_router", "prompt_router",
        "risk_aware_router", "risk_reason",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise BFCLFailureAwareConfirmationError("evaluation record schema differs")
    if _canonical({key: value[key] for key in row.anchor_value()}) != _canonical(
        row.anchor_value()
    ):
        raise BFCLFailureAwareConfirmationError("evaluation row anchor differs")
    for name in ("probe_router", "prompt_router", "risk_aware_router"):
        prediction = value[name]
        if prediction is not None and (type(prediction) is not int or prediction not in (0, 1)):
            raise BFCLFailureAwareConfirmationError("evaluation prediction differs")
    if value["probe_router"] is None or value["risk_aware_router"] is None:
        raise BFCLFailureAwareConfirmationError("probe or risk route is null")
    logit = value["probe_logit"]
    probability = value["probe_probability_class_1"]
    if (
        type(logit) is not float
        or not math.isfinite(logit)
        or type(probability) is not float
        or not math.isfinite(probability)
        or not 0 <= probability <= 1
    ):
        raise BFCLFailureAwareConfirmationError("evaluation probe score differs")
    expected_probability = (
        1.0 / (1.0 + math.exp(-logit))
        if logit >= 0
        else math.exp(logit) / (1.0 + math.exp(logit))
    )
    if (
        not math.isclose(probability, expected_probability, rel_tol=0.0, abs_tol=1e-15)
        or value["probe_router"] != int(probability >= 0.5)
    ):
        raise BFCLFailureAwareConfirmationError("evaluation probe replay algebra differs")
    expected_risk, expected_reason = apply_risk_policy(probability, value["prompt_router"])
    if value["risk_aware_router"] != expected_risk or value["risk_reason"] != expected_reason:
        raise BFCLFailureAwareConfirmationError("evaluation risk policy differs")


def validate_evaluation_report(
    value: Mapping[str, Any],
    *,
    context: EvaluationContext,
    expected_marker_reference: Mapping[str, Any] | None = None,
) -> None:
    expected_keys = {
        "anchors", "boundaries", "evaluation_version", "execution",
        "marker_reference", "metrics", "persistence", "records", "records_sha256",
        "risk_policy", "routers", "row_count", "runtime_identity", "scope",
        "semantic_sha256", "status",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise BFCLFailureAwareConfirmationError("evaluation report schema differs")
    if value["semantic_sha256"] != _semantic(value):
        raise BFCLFailureAwareConfirmationError("evaluation report semantic differs")
    expected_envelope = {
        "anchors": {
            "checkpoint_file_sha256": context.checkpoint_file_sha256,
            "contract_file_sha256": CONTRACT_FILE_SHA256,
            "contract_semantic_sha256": context.contract_value["semantic_sha256"],
            "dataset_fingerprint": context.dataset_fingerprint,
            "materialization_manifest_file_sha256": context.manifest_file_sha256,
        },
        "boundaries": {
            "bfcl_answer_correctness_evaluated": False,
            "metric_computed": True,
            "prediction_replay_performed": True,
            "probe_fit_or_refit_performed": False,
            "router_or_threshold_selection_performed": False,
            "tool_execution_performed": False,
        },
        "evaluation_version": 1,
        "persistence": {
            "hidden_values_persisted_in_result": False,
            "per_row_records_local_only": True,
            "raw_question_or_tool_payload_persisted": False,
            "tracked_per_row_predictions": False,
        },
        "risk_policy": dict(context.contract_value["risk_policy"]),
        "routers": dict(context.contract_value["routers"]),
        "row_count": EXPECTED_ROWS,
        "runtime_identity": dict(context.runtime),
        "scope": EVALUATION_SCOPE,
        "status": "complete",
    }
    for key, expected in expected_envelope.items():
        if _canonical(value[key]) != _canonical(expected):
            raise BFCLFailureAwareConfirmationError(f"evaluation report {key} differs")
    _validate_stored_execution(value["execution"])
    marker = value["marker_reference"]
    expected_marker_path = EvaluationPaths.production().marker.relative_to(PROJECT_ROOT).as_posix()
    if (
        type(marker) is not dict
        or set(marker) != {"file_sha256", "relative_path", "size_bytes"}
        or type(marker["file_sha256"]) is not str
        or _SHA256.fullmatch(marker["file_sha256"]) is None
        or type(marker["size_bytes"]) is not int
        or marker["size_bytes"] <= 0
        or marker["relative_path"] != expected_marker_path
        or (expected_marker_reference is not None and marker != expected_marker_reference)
    ):
        raise BFCLFailureAwareConfirmationError("evaluation marker reference differs")
    records = value["records"]
    if (
        type(records) is not list
        or len(records) != EXPECTED_ROWS
        or value["records_sha256"] != _sha256_bytes(_canonical(records))
    ):
        raise BFCLFailureAwareConfirmationError("evaluation record inventory differs")
    for row, record in zip(context.rows, records, strict=True):
        _validate_evaluation_record(record, row)
        source_prompt = context.materialized[row.position]["prompt_router"]["prediction"]
        if record["prompt_router"] != source_prompt:
            raise BFCLFailureAwareConfirmationError("stored prompt route differs")
    expected_metrics = compute_routing_metrics(records)
    if _canonical(value["metrics"]) != _canonical(expected_metrics):
        raise BFCLFailureAwareConfirmationError("evaluation metric algebra differs")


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
            "report_semantic_sha256": report["semantic_sha256"],
            "risk_policy": dict(report["risk_policy"]),
            "routers": dict(report["routers"]),
            "row_count": EXPECTED_ROWS,
            "scope": EVALUATION_EVIDENCE_SCOPE,
            "status": "complete",
        }
    )
    _scan_tracked(value)
    return value


def _verify_evaluation_final(
    paths: EvaluationPaths,
    *,
    context: EvaluationContext,
    require_evidence: bool,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if not paths.final_report.is_file():
        raise BFCLFailureAwareConfirmationError("evaluation final report is absent")
    report = _load_json(paths.final_report, "evaluation report", root=paths.root)
    validate_evaluation_report(report, context=context)
    evidence = None
    if paths.evidence.exists():
        evidence = _load_json(paths.evidence, "evaluation evidence", root=paths.root)
        expected = _build_evaluation_evidence(report=report, report_path=paths.final_report)
        if _canonical(evidence) != _canonical(expected):
            raise BFCLFailureAwareConfirmationError("evaluation evidence differs")
        _scan_tracked(evidence)
    elif require_evidence:
        raise BFCLFailureAwareConfirmationError("evaluation evidence is absent")
    return report, evidence


def _start_evaluation(context: EvaluationContext) -> TransactionSummary:
    paths = EvaluationPaths.production()
    marker, marker_reference = _begin_evaluation_attempt(context, paths)
    outcome = _fatal_warning(
        "BFCL failure-aware evaluation", lambda: run_evaluation_numeric(context)
    )
    _assert_evaluation_context_unchanged(context)
    report = _build_evaluation_report(
        context=context, outcome=outcome, marker_reference=marker_reference
    )
    _atomic("_write_exclusive", paths.candidate_report, _pretty(report), root=paths.root)
    if _canonical(_load_json(paths.marker, "evaluation marker", root=paths.root)) != _canonical(marker):
        raise BFCLFailureAwareConfirmationError("evaluation marker changed")
    validate_evaluation_report(
        report, context=context, expected_marker_reference=marker_reference
    )
    evidence = _build_evaluation_evidence(
        report=report, report_path=paths.candidate_report
    )
    evidence["local_report"]["relative_path"] = paths.final_report.relative_to(PROJECT_ROOT).as_posix()
    evidence["semantic_sha256"] = _semantic(evidence)
    _scan_tracked(evidence)
    paths.marker.unlink()
    _atomic("_fsync_directory", paths.candidate)
    _atomic("_rename_directory_no_replace", paths.candidate, paths.final)
    expected_evidence = _build_evaluation_evidence(
        report=report, report_path=paths.final_report
    )
    if _canonical(evidence) != _canonical(expected_evidence):
        raise BFCLFailureAwareConfirmationError("evaluation evidence prevalidation differs")
    _atomic("_write_no_clobber", paths.evidence, _pretty(evidence), root=paths.root)
    _verify_evaluation_final(paths, context=context, require_evidence=True)
    return _summary(action="evaluation-run", replay=True, metric=True)


def _finalize_evaluation_evidence(
    context: EvaluationContext, paths: EvaluationPaths,
) -> TransactionSummary:
    report, evidence = _verify_evaluation_final(
        paths, context=context, require_evidence=False
    )
    if evidence is not None:
        return _summary(action="evaluation-skip")
    value = _build_evaluation_evidence(report=report, report_path=paths.final_report)
    _atomic("_write_no_clobber", paths.evidence, _pretty(value), root=paths.root)
    _verify_evaluation_final(paths, context=context, require_evidence=True)
    return _summary(action="evaluation-finalize-evidence")


def run_production_evaluation(
    context: EvaluationContext | None = None,
) -> TransactionSummary:
    active = context or verify_evaluation_context(require_clean=True)
    if type(active._authorization) is not _EvaluationAuthorization:
        raise BFCLFailureAwareConfirmationError("evaluation context is unauthorized")
    _assert_evaluation_context_unchanged(active)
    paths = EvaluationPaths.production()
    state = inspect_evaluation_state(paths)
    if state == "start":
        return _start_evaluation(active)
    if state == "finalize_evidence":
        return _finalize_evaluation_evidence(active, paths)
    _verify_evaluation_final(paths, context=active, require_evidence=True)
    return _summary(action="evaluation-skip")


def verify_production_evaluation() -> TransactionSummary:
    context = verify_evaluation_context(require_clean=False)
    paths = EvaluationPaths.production()
    if inspect_evaluation_state(paths) != "skip":
        raise BFCLFailureAwareConfirmationError("complete evaluation is required")
    _verify_evaluation_final(paths, context=context, require_evidence=True)
    return _summary(action="evaluation-verified")


def strict_replay_production_evaluation() -> TransactionSummary:
    context = verify_evaluation_context(require_clean=False)
    paths = EvaluationPaths.production()
    if inspect_evaluation_state(paths) != "skip":
        raise BFCLFailureAwareConfirmationError("complete evaluation is required")
    report, _ = _verify_evaluation_final(paths, context=context, require_evidence=True)
    outcome = _fatal_warning(
        "BFCL failure-aware strict replay", lambda: run_evaluation_numeric(context)
    )
    if (
        _canonical(outcome["records"]) != _canonical(report["records"])
        or _canonical(outcome["metrics"]) != _canonical(report["metrics"])
    ):
        raise BFCLFailureAwareConfirmationError("strict evaluation replay differs")
    return _summary(action="evaluation-strict-replay", replay=True, metric=True)


def public_error_types() -> tuple[type[BaseException], ...]:
    shared = _shared()
    holdout = _holdout()
    return (
        BFCLFailureAwareConfirmationError,
        contract.BFCLFailureAwareConfirmationContractError,
        shared.ToolFailBenchRoutingPilotError,
        holdout.ToolFailBenchRiskAwareHoldoutError,
    )
