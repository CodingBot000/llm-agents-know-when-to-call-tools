"""Validator-only recovery and continuation adapter for Phase 9.

The original v1 runner bytes remain immutable because they are embedded in the
preserved first-shard report.  This adapter applies only the preregistered
runtime-report schema correction, preserves that source candidate, copies its
already-computed report/tensor into the final shard without model execution,
and then reuses the v1 scientific implementation for the remaining shards and
evaluation.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import stat
from typing import Any, Callable, Iterator, Mapping, Sequence

from agent_tool_reliability.agent import (
    toolfailbench_risk_aware_holdout as v1,
    toolfailbench_routing_pilot as inherited,
)
from agent_tool_reliability.evaluation import (
    toolfailbench_risk_aware_holdout_recovery_contract as recovery_contract,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_FILE_SHA256 = (
    "89da451d65d7131c952675ab41c1cd92dc1579e8ef401d1c67885e02b5fb505d"
)
CONTRACT_SEMANTIC_SHA256 = (
    "02873e7632f3d5ce16a2ce1d2585811b2818391352966d6d5368ad332cd70ce5"
)
PREREGISTRATION_COMMIT = "8970fdfe7cb924bcec59a993574d3e310de8e73f"
PREREGISTRATION_TREE = "94a6d66d3b7e602622bc5a03c57a61a20b2798f0"
RUNNER_RELATIVE_PATHS = recovery_contract.PLANNED_RUNNER_RELATIVE_PATHS
FIRST_SHARD = "cybersecurity__control"
RECOVERY_MARKER_NAME = "attempt.v2.json"
RECOVERY_MARKER_STATUS = "risk-aware-holdout-first-shard-recovery-v2-armed"

_V1_RUNNER_RELATIVE_PATHS = tuple(v1.RUNNER_RELATIVE_PATHS)
_V1_PREREGISTRATION_COMMIT = v1.PREREGISTRATION_COMMIT
_V1_PREREGISTRATION_TREE = v1.PREREGISTRATION_TREE
_ORIGINAL_VALIDATE_STORED_EXECUTION = v1._validate_stored_execution
_ORIGINAL_INSPECT_SHARD_STATE = v1.inspect_shard_state
_ORIGINAL_VALIDATE_ROOT_INVENTORY = v1._validate_materialization_root_inventory
_ORIGINAL_RUNTIME_VALIDATOR = inherited._validate_model_runtime


class ToolFailBenchRiskAwareHoldoutV2Error(RuntimeError):
    """The recovery, continuation, or fixed provenance differs."""


@dataclass(frozen=True, slots=True)
class FileSnapshot:
    inode: int
    mode: int
    modified_time_ns: int
    size_bytes: int
    file_sha256: str


@dataclass(frozen=True, slots=True)
class RecoveryPaths:
    root: Path
    source_candidate: Path
    candidate: Path
    final: Path
    evidence: Path

    @classmethod
    def production(cls) -> "RecoveryPaths":
        return cls(
            root=PROJECT_ROOT,
            source_candidate=(
                PROJECT_ROOT / recovery_contract.SOURCE_CANDIDATE_RELATIVE_PATH
            ),
            candidate=(
                PROJECT_ROOT / recovery_contract.RECOVERY_CANDIDATE_RELATIVE_PATH
            ),
            final=(
                PROJECT_ROOT / recovery_contract.RECOVERED_FINAL_RELATIVE_PATH
            ),
            evidence=(
                PROJECT_ROOT
                / recovery_contract.RECOVERED_SHARD_EVIDENCE_RELATIVE_PATH
            ),
        )

    @classmethod
    def fixture(cls, root: Path) -> "RecoveryPaths":
        resolved = root.resolve()
        project = PROJECT_ROOT.resolve()
        if resolved == project or project in resolved.parents or resolved in project.parents:
            raise ToolFailBenchRiskAwareHoldoutV2Error(
                "fixture root overlaps project root"
            )
        return cls(
            root=resolved,
            source_candidate=resolved / "source/.first.candidate",
            candidate=resolved / "local/.first.recovery-v2.candidate",
            final=resolved / "local/first",
            evidence=resolved / "local/first.evidence.json",
        )

    @property
    def marker(self) -> Path:
        return self.candidate / RECOVERY_MARKER_NAME

    @property
    def candidate_report(self) -> Path:
        return self.candidate / v1.SHARD_REPORT_NAME

    @property
    def candidate_tensor(self) -> Path:
        return self.candidate / v1.SHARD_TENSOR_NAME

    @property
    def final_report(self) -> Path:
        return self.final / v1.SHARD_REPORT_NAME

    @property
    def final_tensor(self) -> Path:
        return self.final / v1.SHARD_TENSOR_NAME


@dataclass(frozen=True, slots=True)
class RecoverySummary:
    action: str
    recovered_rows: int
    source_candidate_modified: bool
    model_loaded: bool
    generation_performed: bool
    feature_forward_performed: bool
    prediction_replay_performed: bool
    metric_computed: bool
    tool_execution_performed: bool
    evidence_file_sha256: str | None
    evidence_semantic_sha256: str | None


@dataclass(frozen=True, slots=True)
class _ProductionRecoveryAuthorization:
    source_files_sha256: str
    execution_files_sha256: str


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


def _semantic(value: Mapping[str, Any]) -> str:
    return _sha256_bytes(
        _canonical(
            {key: child for key, child in value.items() if key != "semantic_sha256"}
        )
    )


def _with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["semantic_sha256"] = _semantic(result)
    return result


def _pretty(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _snapshot(path: Path, *, root: Path, label: str) -> FileSnapshot:
    try:
        v1._assert_no_symlink(path, root=root, allow_missing=False)
    except v1.ToolFailBenchRiskAwareHoldoutError as error:
        raise ToolFailBenchRiskAwareHoldoutV2Error(str(error)) from None
    before = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode):
        raise ToolFailBenchRiskAwareHoldoutV2Error(
            f"{label} is not a regular file"
        )
    digest = _sha256_file(path)
    after = path.stat(follow_symlinks=False)
    if (
        before.st_ino, before.st_mode, before.st_size, before.st_mtime_ns,
    ) != (
        after.st_ino, after.st_mode, after.st_size, after.st_mtime_ns,
    ):
        raise ToolFailBenchRiskAwareHoldoutV2Error(
            f"{label} changed while hashing"
        )
    return FileSnapshot(
        inode=after.st_ino,
        mode=after.st_mode,
        modified_time_ns=after.st_mtime_ns,
        size_bytes=after.st_size,
        file_sha256=digest,
    )


def _source_snapshots(
    paths: RecoveryPaths,
    *, expected_files: Mapping[str, Mapping[str, Any]],
) -> dict[str, FileSnapshot]:
    try:
        v1._assert_no_symlink(
            paths.source_candidate, root=paths.root, allow_missing=False
        )
    except v1.ToolFailBenchRiskAwareHoldoutError as error:
        raise ToolFailBenchRiskAwareHoldoutV2Error(str(error)) from None
    if not paths.source_candidate.is_dir() or {
        item.name for item in paths.source_candidate.iterdir()
    } != set(expected_files):
        raise ToolFailBenchRiskAwareHoldoutV2Error(
            "source candidate inventory differs"
        )
    result: dict[str, FileSnapshot] = {}
    for name, expected in expected_files.items():
        snapshot = _snapshot(
            paths.source_candidate / name,
            root=paths.root,
            label=f"source candidate {name}",
        )
        if (
            snapshot.file_sha256 != expected["file_sha256"]
            or snapshot.size_bytes != expected["size_bytes"]
        ):
            raise ToolFailBenchRiskAwareHoldoutV2Error(
                f"source candidate bytes differ: {name}"
            )
        result[name] = snapshot
    return result


def _corrected_runtime_validator(value: Any) -> None:
    if type(value) is not dict:
        raise inherited.ToolFailBenchRoutingPilotError(
            "model runtime must be an object"
        )
    exact = {
        "attention_implementation": "eager",
        "floating_parameter_dtypes": ["float16"],
        "input_output_embeddings_tied": True,
        "loading_info_counts": {
            "error_msgs": 0,
            "mismatched_keys": 0,
            "missing_keys": 0,
            "unexpected_keys": 0,
        },
        "model_class": "Qwen3ForCausalLM",
        "parameter_devices": ["mps"],
        "runtime_parameter_count": 1_720_574_976,
        "silent_device_fallback": False,
    }
    for key, expected in exact.items():
        if _canonical(value.get(key)) != _canonical(expected):
            raise inherited.ToolFailBenchRoutingPilotError(
                "model runtime value differs"
            )
    if value.get("base_model_class") not in {None, "Qwen3Model"}:
        raise inherited.ToolFailBenchRoutingPilotError(
            "model runtime base class differs"
        )
    for key in (
        "checkpoint_load_seconds", "device_transfer_seconds",
        "model_memory_footprint_bytes",
    ):
        observed = value.get(key)
        if (
            type(observed) not in {int, float}
            or not math.isfinite(float(observed))
            or observed < 0
        ):
            raise inherited.ToolFailBenchRoutingPilotError(
                "model runtime timing or size differs"
            )


def _validate_stored_with_profile(
    value: Any,
    *,
    runner_paths: Sequence[str],
    preregistration_commit: str,
    preregistration_tree: str,
) -> dict[str, Any]:
    saved = (
        v1.RUNNER_RELATIVE_PATHS,
        v1.PREREGISTRATION_COMMIT,
        v1.PREREGISTRATION_TREE,
    )
    try:
        v1.RUNNER_RELATIVE_PATHS = tuple(runner_paths)
        v1.PREREGISTRATION_COMMIT = preregistration_commit
        v1.PREREGISTRATION_TREE = preregistration_tree
        return _ORIGINAL_VALIDATE_STORED_EXECUTION(value)
    finally:
        (
            v1.RUNNER_RELATIVE_PATHS,
            v1.PREREGISTRATION_COMMIT,
            v1.PREREGISTRATION_TREE,
        ) = saved


def _mixed_validate_stored_execution(value: Any) -> dict[str, Any]:
    files = value.get("files") if type(value) is dict else None
    names = set(files) if type(files) is dict else set()
    if names == set(_V1_RUNNER_RELATIVE_PATHS):
        return _validate_stored_with_profile(
            value,
            runner_paths=_V1_RUNNER_RELATIVE_PATHS,
            preregistration_commit=_V1_PREREGISTRATION_COMMIT,
            preregistration_tree=_V1_PREREGISTRATION_TREE,
        )
    if names == set(RUNNER_RELATIVE_PATHS):
        return _validate_stored_with_profile(
            value,
            runner_paths=RUNNER_RELATIVE_PATHS,
            preregistration_commit=PREREGISTRATION_COMMIT,
            preregistration_tree=PREREGISTRATION_TREE,
        )
    raise v1.ToolFailBenchRiskAwareHoldoutError(
        "stored runner inventory differs"
    )


def _evidence_orphans(path: Path) -> tuple[Path, ...]:
    if not path.parent.exists():
        return ()
    return tuple(sorted(path.parent.glob(f".{path.name}.*.candidate")))


def _production_recovery_state() -> str:
    paths = RecoveryPaths.production()
    _source_snapshots(paths, expected_files=recovery_contract.SOURCE_FILES)
    for path in (paths.candidate, paths.final, paths.evidence):
        try:
            v1._assert_no_symlink(path, root=PROJECT_ROOT, allow_missing=True)
        except v1.ToolFailBenchRiskAwareHoldoutError as error:
            raise ToolFailBenchRiskAwareHoldoutV2Error(str(error)) from None
    if _evidence_orphans(paths.evidence):
        raise ToolFailBenchRiskAwareHoldoutV2Error(
            "orphan recovered-shard evidence blocks progress"
        )
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise ToolFailBenchRiskAwareHoldoutV2Error(
            "recovery candidate requires inspection; retry forbidden"
        )
    final = paths.final.exists()
    evidence = paths.evidence.exists()
    if evidence and not final:
        raise ToolFailBenchRiskAwareHoldoutV2Error(
            "recovered shard evidence exists without final"
        )
    if not final:
        return "start"
    if not paths.final.is_dir() or {
        item.name for item in paths.final.iterdir()
    } != {v1.SHARD_REPORT_NAME, v1.SHARD_TENSOR_NAME}:
        raise ToolFailBenchRiskAwareHoldoutV2Error(
            "recovered shard final inventory differs"
        )
    return "skip" if evidence else "finalize_evidence"


def _patched_inspect_shard_state(paths: v1.ShardPaths) -> str:
    if paths == v1.ShardPaths.production(FIRST_SHARD):
        try:
            return _production_recovery_state()
        except ToolFailBenchRiskAwareHoldoutV2Error as error:
            raise v1.ToolFailBenchRiskAwareHoldoutError(str(error)) from None
    return _ORIGINAL_INSPECT_SHARD_STATE(paths)


def _patched_validate_root_inventory() -> None:
    root = PROJECT_ROOT / v1.holdout_contract.MATERIALIZATION_ROOT_RELATIVE_PATH
    v1._assert_no_symlink(root, root=PROJECT_ROOT, allow_missing=True)
    if not root.exists():
        return
    if not root.is_dir():
        raise v1.ToolFailBenchRiskAwareHoldoutError(
            "materialization root is not a directory"
        )
    allowed = {
        name
        for slug in v1.shard_slugs()
        for name in (
            slug, f".{slug}.candidate", f"{slug}{v1.SHARD_EVIDENCE_SUFFIX}",
        )
    }
    allowed.add(Path(recovery_contract.RECOVERY_CANDIDATE_RELATIVE_PATH).name)
    unexpected = sorted(item.name for item in root.iterdir() if item.name not in allowed)
    if unexpected:
        raise v1.ToolFailBenchRiskAwareHoldoutError(
            f"unexpected materialization root inventory: {unexpected}"
        )


@contextmanager
def _configured_v1() -> Iterator[None]:
    saved = (
        v1.RUNNER_RELATIVE_PATHS,
        v1.PREREGISTRATION_COMMIT,
        v1.PREREGISTRATION_TREE,
        v1._validate_stored_execution,
        v1.inspect_shard_state,
        v1._validate_materialization_root_inventory,
        inherited._validate_model_runtime,
    )
    try:
        v1.RUNNER_RELATIVE_PATHS = tuple(RUNNER_RELATIVE_PATHS)
        v1.PREREGISTRATION_COMMIT = PREREGISTRATION_COMMIT
        v1.PREREGISTRATION_TREE = PREREGISTRATION_TREE
        v1._validate_stored_execution = _mixed_validate_stored_execution
        v1.inspect_shard_state = _patched_inspect_shard_state
        v1._validate_materialization_root_inventory = _patched_validate_root_inventory
        inherited._validate_model_runtime = _corrected_runtime_validator
        yield
    finally:
        (
            v1.RUNNER_RELATIVE_PATHS,
            v1.PREREGISTRATION_COMMIT,
            v1.PREREGISTRATION_TREE,
            v1._validate_stored_execution,
            v1.inspect_shard_state,
            v1._validate_materialization_root_inventory,
            inherited._validate_model_runtime,
        ) = saved


def _verify_recovery_contract() -> None:
    path = PROJECT_ROOT / recovery_contract.CONTRACT_RELATIVE_PATH
    if (
        not path.is_file()
        or _sha256_file(path) != CONTRACT_FILE_SHA256
        or json.loads(path.read_text(encoding="utf-8")).get("semantic_sha256")
        != CONTRACT_SEMANTIC_SHA256
    ):
        raise ToolFailBenchRiskAwareHoldoutV2Error(
            "recovery contract differs"
        )
    try:
        summary = recovery_contract.verify_contract_file()
    except recovery_contract.ToolFailBenchRiskAwareHoldoutRecoveryContractError as error:
        raise ToolFailBenchRiskAwareHoldoutV2Error(str(error)) from None
    if (
        summary["contract_file_sha256"] != CONTRACT_FILE_SHA256
        or summary["contract_semantic_sha256"] != CONTRACT_SEMANTIC_SHA256
    ):
        raise ToolFailBenchRiskAwareHoldoutV2Error(
            "recovery contract verification differs"
        )


def verify_materialization_context(*, require_clean: bool = True) -> Any:
    _verify_recovery_contract()
    try:
        with _configured_v1():
            return v1.verify_materialization_context(require_clean=require_clean)
    except (
        v1.ToolFailBenchRiskAwareHoldoutError,
        inherited.ToolFailBenchRoutingPilotError,
    ) as error:
        raise ToolFailBenchRiskAwareHoldoutV2Error(str(error)) from None


def _build_recovery_marker(context: Any) -> dict[str, Any]:
    source_files = {
        name: dict(reference)
        for name, reference in sorted(recovery_contract.SOURCE_FILES.items())
    }
    return _with_semantic(
        {
            "attempt_number": 1,
            "boundaries": {
                "feature_forward_performed": False,
                "generation_performed": False,
                "metric_computed": False,
                "source_candidate_read_started": False,
                "tool_execution_performed": False,
            },
            "contract_file_sha256": CONTRACT_FILE_SHA256,
            "execution": dict(context.execution),
            "failure_evidence_file_sha256": (
                recovery_contract.FAILURE_EVIDENCE_FILE_SHA256
            ),
            "marker_version": 2,
            "scope": recovery_contract.SCOPE,
            "source_candidate": {
                "files": source_files,
                "relative_path": recovery_contract.SOURCE_CANDIDATE_RELATIVE_PATH,
            },
            "status": RECOVERY_MARKER_STATUS,
        }
    )


def _file_reference(path: Path, *, root: Path) -> dict[str, Any]:
    return {
        "file_sha256": _sha256_file(path),
        "relative_path": path.relative_to(root).as_posix(),
        "size_bytes": path.stat().st_size,
    }


def _recovery_summary(action: str, paths: RecoveryPaths) -> RecoverySummary:
    evidence = None
    if paths.evidence.exists():
        evidence = json.loads(paths.evidence.read_text(encoding="utf-8"))
    return RecoverySummary(
        action=action,
        recovered_rows=48 if paths.final.exists() else 0,
        source_candidate_modified=False,
        model_loaded=False,
        generation_performed=False,
        feature_forward_performed=False,
        prediction_replay_performed=False,
        metric_computed=False,
        tool_execution_performed=False,
        evidence_file_sha256=(
            _sha256_file(paths.evidence) if evidence is not None else None
        ),
        evidence_semantic_sha256=(
            evidence.get("semantic_sha256") if evidence is not None else None
        ),
    )


def _publish_recovered_source(
    *,
    paths: RecoveryPaths,
    context: Any,
    expected_files: Mapping[str, Mapping[str, Any]],
    marker: Mapping[str, Any],
    validate_candidate: Callable[[Path, Path], None],
    build_evidence: Callable[[], Mapping[str, Any]],
    validate_final: Callable[[], None],
    authorization: object | None,
    after_marker: Callable[[], None] | None = None,
) -> None:
    production = paths == RecoveryPaths.production()
    if production:
        expected_authorization = _ProductionRecoveryAuthorization(
            source_files_sha256=_sha256_bytes(_canonical(expected_files)),
            execution_files_sha256=context.execution["files_sha256"],
        )
        if authorization != expected_authorization:
            raise ToolFailBenchRiskAwareHoldoutV2Error(
                "production recovery authorization differs"
            )
    elif PROJECT_ROOT.resolve() in paths.root.resolve().parents:
        raise ToolFailBenchRiskAwareHoldoutV2Error(
            "fixture recovery overlaps project root"
        )
    try:
        v1._atomic_call("_mkdir_exclusive", paths.candidate, root=paths.root)
        v1._atomic_call(
            "_write_exclusive", paths.marker, _pretty(marker), root=paths.root
        )
    except (v1.ToolFailBenchRiskAwareHoldoutError, inherited.ToolFailBenchRoutingPilotError) as error:
        raise ToolFailBenchRiskAwareHoldoutV2Error(str(error)) from None
    if after_marker is not None:
        after_marker()
    before = _source_snapshots(paths, expected_files=expected_files)
    try:
        v1._atomic_call(
            "_write_exclusive",
            paths.candidate_tensor,
            (paths.source_candidate / v1.SHARD_TENSOR_NAME).read_bytes(),
            root=paths.root,
        )
        v1._atomic_call(
            "_write_exclusive",
            paths.candidate_report,
            (paths.source_candidate / v1.SHARD_REPORT_NAME).read_bytes(),
            root=paths.root,
        )
        validate_candidate(paths.candidate_report, paths.candidate_tensor)
        if _source_snapshots(paths, expected_files=expected_files) != before:
            raise ToolFailBenchRiskAwareHoldoutV2Error(
                "source candidate changed during recovery"
            )
        paths.marker.unlink()
        v1._atomic_call("_fsync_directory", paths.candidate)
        v1._atomic_call(
            "_rename_directory_no_replace", paths.candidate, paths.final
        )
        evidence = dict(build_evidence())
        v1._atomic_call(
            "_write_no_clobber", paths.evidence, _pretty(evidence), root=paths.root
        )
        validate_final()
    except ToolFailBenchRiskAwareHoldoutV2Error:
        raise
    except (v1.ToolFailBenchRiskAwareHoldoutError, inherited.ToolFailBenchRoutingPilotError) as error:
        raise ToolFailBenchRiskAwareHoldoutV2Error(str(error)) from None
    if _source_snapshots(paths, expected_files=expected_files) != before:
        raise ToolFailBenchRiskAwareHoldoutV2Error(
            "source candidate changed after recovery"
        )


def inspect_recovery_state() -> str:
    _verify_recovery_contract()
    return _production_recovery_state()


def run_production_recovery(context: Any | None = None) -> RecoverySummary:
    active = context or verify_materialization_context(require_clean=True)
    paths = RecoveryPaths.production()
    state = _production_recovery_state()
    try:
        with _configured_v1():
            v1._assert_context_unchanged(active)
            shard_context = v1._shard_context(active, FIRST_SHARD)
            shard_paths = v1.ShardPaths.production(FIRST_SHARD)
            if state == "skip":
                v1._verify_shard(
                    shard_paths,
                    context=shard_context,
                    full_dataset_fingerprint=active.dataset_fingerprint,
                    require_evidence=True,
                )
                return _recovery_summary("recovery-skip", paths)
            if state == "finalize_evidence":
                v1._finalize_shard_evidence(
                    shard_paths,
                    context=shard_context,
                    full_dataset_fingerprint=active.dataset_fingerprint,
                )
                return _recovery_summary("recovery-finalize-evidence", paths)
            marker = _build_recovery_marker(active)
            authorization = _ProductionRecoveryAuthorization(
                source_files_sha256=_sha256_bytes(
                    _canonical(recovery_contract.SOURCE_FILES)
                ),
                execution_files_sha256=active.execution["files_sha256"],
            )

            def validate_candidate(report_path: Path, tensor_path: Path) -> None:
                report = json.loads(report_path.read_text(encoding="utf-8"))
                v1.validate_shard_report(
                    report,
                    context=shard_context,
                    paths=shard_paths,
                    tensor_path=tensor_path,
                    full_dataset_fingerprint=active.dataset_fingerprint,
                )

            def build_evidence() -> Mapping[str, Any]:
                report = json.loads(paths.final_report.read_text(encoding="utf-8"))
                return v1._build_shard_evidence(report=report, paths=shard_paths)

            def validate_final() -> None:
                v1._verify_shard(
                    shard_paths,
                    context=shard_context,
                    full_dataset_fingerprint=active.dataset_fingerprint,
                    require_evidence=True,
                )

            _publish_recovered_source(
                paths=paths,
                context=active,
                expected_files=recovery_contract.SOURCE_FILES,
                marker=marker,
                validate_candidate=validate_candidate,
                build_evidence=build_evidence,
                validate_final=validate_final,
                authorization=authorization,
            )
            v1._assert_context_unchanged(active)
            return _recovery_summary("first-shard-recovered", paths)
    except (
        v1.ToolFailBenchRiskAwareHoldoutError,
        inherited.ToolFailBenchRoutingPilotError,
    ) as error:
        raise ToolFailBenchRiskAwareHoldoutV2Error(str(error)) from None


def verify_production_recovery() -> RecoverySummary:
    context = verify_materialization_context(require_clean=False)
    if _production_recovery_state() != "skip":
        raise ToolFailBenchRiskAwareHoldoutV2Error(
            "complete first-shard recovery is required"
        )
    return run_production_recovery(context)


def inspect_materialization_state(context: Any | None = None) -> str:
    _verify_recovery_contract()
    recovery = _production_recovery_state()
    if recovery != "skip":
        return "recover-first-shard"
    try:
        with _configured_v1():
            if context is not None:
                v1._verify_shard(
                    v1.ShardPaths.production(FIRST_SHARD),
                    context=v1._shard_context(context, FIRST_SHARD),
                    full_dataset_fingerprint=context.dataset_fingerprint,
                    require_evidence=True,
                )
            return v1.inspect_materialization_state(context)
    except v1.ToolFailBenchRiskAwareHoldoutError as error:
        raise ToolFailBenchRiskAwareHoldoutV2Error(str(error)) from None


def run_production_materialization(context: Any | None = None) -> Any:
    _verify_recovery_contract()
    active = context or verify_materialization_context(require_clean=True)
    if _production_recovery_state() != "skip":
        raise ToolFailBenchRiskAwareHoldoutV2Error(
            "first shard must be recovered before continuation"
        )
    try:
        with _configured_v1():
            v1._verify_shard(
                v1.ShardPaths.production(FIRST_SHARD),
                context=v1._shard_context(active, FIRST_SHARD),
                full_dataset_fingerprint=active.dataset_fingerprint,
                require_evidence=True,
            )
            return v1.run_production_materialization(active)
    except (
        v1.ToolFailBenchRiskAwareHoldoutError,
        inherited.ToolFailBenchRoutingPilotError,
    ) as error:
        raise ToolFailBenchRiskAwareHoldoutV2Error(str(error)) from None


def verify_production_materialization() -> Any:
    _verify_recovery_contract()
    try:
        with _configured_v1():
            return v1.verify_production_materialization()
    except (
        v1.ToolFailBenchRiskAwareHoldoutError,
        inherited.ToolFailBenchRoutingPilotError,
    ) as error:
        raise ToolFailBenchRiskAwareHoldoutV2Error(str(error)) from None


def verify_evaluation_context(*, require_clean: bool = True) -> Any:
    _verify_recovery_contract()
    try:
        with _configured_v1():
            return v1.verify_evaluation_context(require_clean=require_clean)
    except (
        v1.ToolFailBenchRiskAwareHoldoutError,
        inherited.ToolFailBenchRoutingPilotError,
    ) as error:
        raise ToolFailBenchRiskAwareHoldoutV2Error(str(error)) from None


def run_production_evaluation(context: Any | None = None) -> Any:
    _verify_recovery_contract()
    active = context or verify_evaluation_context(require_clean=True)
    try:
        with _configured_v1():
            return v1.run_production_evaluation(active)
    except (
        v1.ToolFailBenchRiskAwareHoldoutError,
        inherited.ToolFailBenchRoutingPilotError,
    ) as error:
        raise ToolFailBenchRiskAwareHoldoutV2Error(str(error)) from None


def verify_production_evaluation() -> Any:
    _verify_recovery_contract()
    try:
        with _configured_v1():
            return v1.verify_production_evaluation()
    except (
        v1.ToolFailBenchRiskAwareHoldoutError,
        inherited.ToolFailBenchRoutingPilotError,
    ) as error:
        raise ToolFailBenchRiskAwareHoldoutV2Error(str(error)) from None


def strict_replay_production_evaluation() -> Any:
    _verify_recovery_contract()
    try:
        with _configured_v1():
            return v1.strict_replay_production_evaluation()
    except (
        v1.ToolFailBenchRiskAwareHoldoutError,
        inherited.ToolFailBenchRoutingPilotError,
    ) as error:
        raise ToolFailBenchRiskAwareHoldoutV2Error(str(error)) from None


def run_fixture_recovery(
    *,
    paths: RecoveryPaths,
    expected_files: Mapping[str, Mapping[str, Any]],
    marker: Mapping[str, Any],
    validate_candidate: Callable[[Path, Path], None],
    evidence: Mapping[str, Any],
    after_marker: Callable[[], None] | None = None,
) -> None:
    class FixtureContext:
        execution = {"files_sha256": "fixture"}

    _publish_recovered_source(
        paths=paths,
        context=FixtureContext(),
        expected_files=expected_files,
        marker=marker,
        validate_candidate=validate_candidate,
        build_evidence=lambda: evidence,
        validate_final=lambda: None,
        authorization=None,
        after_marker=after_marker,
    )


def shard_slugs() -> tuple[str, ...]:
    return v1.shard_slugs()


def materialization_manifest_path() -> Path:
    return v1._aggregate_manifest_path()


EvaluationPaths = v1.EvaluationPaths


def public_error_types() -> tuple[type[BaseException], ...]:
    return (
        ToolFailBenchRiskAwareHoldoutV2Error,
        v1.ToolFailBenchRiskAwareHoldoutError,
        inherited.ToolFailBenchRoutingPilotError,
    )
