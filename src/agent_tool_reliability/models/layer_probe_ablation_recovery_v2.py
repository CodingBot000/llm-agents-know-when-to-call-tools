"""Verifier-only recovery for the preserved Phase 12 final bundle.

The original production command is never called here.  Recovery validates the
preserved final marker/checkpoint/report with the corrected Git SHA-1 boundary,
publishes a separate recovery receipt, and then publishes aggregate-only result
evidence.  It does not load the source feature tensor, fit, or recalculate a
score.  A separate read-only strict replay is available only after evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Literal, Mapping

from agent_tool_reliability.evaluation import layer_probe_ablation_contract as original_contract
from agent_tool_reliability.evaluation import layer_probe_ablation_failure as failure
from agent_tool_reliability.evaluation import (
    layer_probe_ablation_recovery_contract_v2 as recovery_contract,
)
from agent_tool_reliability.evaluation import unified_eval_harness as raw_free
from agent_tool_reliability.models import layer_probe_ablation as original
from agent_tool_reliability.models import probe_training_v2 as probe
from agent_tool_reliability.models.provenance import (
    canonical_json_bytes,
    sha256_bytes,
    sha256_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_NAMESPACE = "phase12_qwen3_layer_probe_ablation_recovery_v2"
ATTEMPT_SCOPE = "phase12-qwen3-layer-probe-ablation-recovery-attempt-v2"
REPORT_SCOPE = "phase12-qwen3-layer-probe-ablation-recovery-report-v2"
EVIDENCE_SCOPE = "phase12-qwen3-single-layer-probe-ablation-recovered-evidence-v2"

EXPECTED_RECOVERY_CONTRACT_FILE_SHA256 = (
    "cccc06fcc1b4bb858ffd0c42ca307a883e2bef344427eb31a387e32b0c929938"
)
EXPECTED_RECOVERY_CONTRACT_SEMANTIC_SHA256 = (
    "f9dd5585a5198869debebbd2cd61de8829fca304322addde010e650b4b36b691"
)
RECOVERY_CONTRACT_COMMIT = recovery_contract.CONTRACT_COMMIT
RECOVERY_CONTRACT_TREE = recovery_contract.CONTRACT_TREE
DESCENDANT_VERIFIER_COMMIT = "f33f6471364fc8e709966c28b207d01b099acdf6"
DESCENDANT_VERIFIER_TREE = "a00137f00483612ce99dcb4f8174a9ce02bd6f01"
RUNNER_RELATIVE_PATHS = recovery_contract.PLANNED_RECOVERY_FILES

ATTEMPT_FILE_NAME = "attempt.v2.json"
REPORT_FILE_NAME = "report.v2.json"
SHA1_PATTERN = re.compile(r"[0-9a-f]{40}")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


class LayerProbeAblationRecoveryError(RuntimeError):
    """A preserved bundle, recovery, or corrected verification invariant failed."""


@dataclass(frozen=True, slots=True)
class RecoveryArtifactPaths:
    project_root: Path
    bundle_parent: Path
    candidate_bundle: Path
    final_bundle: Path
    candidate_marker: Path
    candidate_report: Path
    final_marker: Path
    final_report: Path
    tracked_result_evidence: Path
    evidence_candidate: Path

    @classmethod
    def production(
        cls, project_root: Path = PROJECT_ROOT
    ) -> "RecoveryArtifactPaths":
        root = project_root.absolute()
        candidate = root / recovery_contract.LOCAL_RECOVERY_CANDIDATE_RELATIVE_PATH
        final = root / recovery_contract.LOCAL_RECOVERY_FINAL_RELATIVE_PATH
        evidence = root / recovery_contract.TRACKED_RESULT_EVIDENCE_RELATIVE_PATH
        return cls(
            project_root=root,
            bundle_parent=final.parent,
            candidate_bundle=candidate,
            final_bundle=final,
            candidate_marker=candidate / ATTEMPT_FILE_NAME,
            candidate_report=candidate / REPORT_FILE_NAME,
            final_marker=final / ATTEMPT_FILE_NAME,
            final_report=final / REPORT_FILE_NAME,
            tracked_result_evidence=evidence,
            evidence_candidate=evidence.parent / f".{evidence.name}.recovery-v2.candidate",
        )

    @classmethod
    def synthetic(cls, root: Path) -> "RecoveryArtifactPaths":
        project_root = root.absolute()
        parent = project_root / "recovery"
        candidate = parent / ".recovery-v2.candidate"
        final = parent / "recovery-v2"
        evidence = project_root / "manifests" / "result-evidence.json"
        return cls(
            project_root=project_root,
            bundle_parent=parent,
            candidate_bundle=candidate,
            final_bundle=final,
            candidate_marker=candidate / ATTEMPT_FILE_NAME,
            candidate_report=candidate / REPORT_FILE_NAME,
            final_marker=final / ATTEMPT_FILE_NAME,
            final_report=final / REPORT_FILE_NAME,
            tracked_result_evidence=evidence,
            evidence_candidate=evidence.parent / f".{evidence.name}.recovery-v2.candidate",
        )


@dataclass(frozen=True, slots=True)
class RecoveryExecutionContext:
    contract_value: Mapping[str, Any]
    runtime_identity: Mapping[str, Any]
    recovery_provenance: Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class OriginalBundleSummary:
    marker_sha256: str
    checkpoint_sha256: str
    checkpoint_size_bytes: int
    checkpoint_semantic_sha256: str
    report_sha256: str
    report_size_bytes: int
    report_semantic_sha256: str


@dataclass(frozen=True, slots=True)
class RecoveryBundleSummary:
    marker_sha256: str
    report_sha256: str
    report_size_bytes: int
    report_semantic_sha256: str


@dataclass(frozen=True, slots=True)
class RecoveredEvidenceSummary:
    file_sha256: str
    size_bytes: int
    semantic_sha256: str
    original_bundle: OriginalBundleSummary
    recovery_bundle: RecoveryBundleSummary


@dataclass(frozen=True, slots=True)
class RecoveryTransactionSummary:
    action: Literal["run", "finalize_evidence", "skip"]
    evidence: RecoveredEvidenceSummary
    metric_values_read: bool
    source_tensor_loaded: bool
    fit_or_score_recalculated: bool


def _semantic(value: Mapping[str, Any]) -> str:
    payload = {key: child for key, child in value.items() if key != "semantic_sha256"}
    return sha256_bytes(canonical_json_bytes(payload))


def _with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = json.loads(canonical_json_bytes(value).decode("utf-8"))
    result["semantic_sha256"] = _semantic(result)
    return result


def _json_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _require_sha1(value: Any, label: str) -> str:
    if type(value) is not str or SHA1_PATTERN.fullmatch(value) is None:
        raise LayerProbeAblationRecoveryError(
            f"{label} must be a lowercase 40-hex Git SHA-1"
        )
    return value


def _require_sha256(value: Any, label: str) -> str:
    if type(value) is not str or SHA256_PATTERN.fullmatch(value) is None:
        raise LayerProbeAblationRecoveryError(
            f"{label} must be a lowercase 64-hex SHA-256"
        )
    return value


def _require_exact_keys(
    value: Mapping[str, Any], expected: set[str], label: str
) -> None:
    if set(value) != expected:
        raise LayerProbeAblationRecoveryError(f"{label} keys differ")


def _assert_ancestor(root: Path, ancestor: str, descendant: str, label: str) -> None:
    result = original._run_git(
        root,
        ["merge-base", "--is-ancestor", ancestor, descendant],
        check=False,
    )
    if result.returncode != 0:
        raise LayerProbeAblationRecoveryError(f"{label} ancestry differs")


def _verify_runner_absent_at_contract(root: Path) -> None:
    for relative in RUNNER_RELATIVE_PATHS:
        result = original._run_git(
            root,
            ["cat-file", "-e", f"{RECOVERY_CONTRACT_COMMIT}:{relative}"],
            check=False,
        )
        if result.returncode == 0:
            raise LayerProbeAblationRecoveryError(
                "recovery runner existed in the contract commit"
            )


def verify_recovery_contract_snapshot(
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Verify immutable contract bytes without replaying pre-output state."""

    if root.absolute() != PROJECT_ROOT.absolute():
        raise LayerProbeAblationRecoveryError("recovery project root differs")
    path = root / recovery_contract.CONTRACT_RELATIVE_PATH
    if (
        path.is_symlink()
        or not path.is_file()
        or sha256_file(path) != EXPECTED_RECOVERY_CONTRACT_FILE_SHA256
    ):
        raise LayerProbeAblationRecoveryError("recovery contract file differs")
    payload = path.read_bytes()
    committed = original._git_file_bytes(
        root, RECOVERY_CONTRACT_COMMIT, recovery_contract.CONTRACT_RELATIVE_PATH
    )
    if payload != committed:
        raise LayerProbeAblationRecoveryError(
            "recovery contract Git blob differs"
        )
    if (
        original._git_text(
            root, ["rev-parse", f"{RECOVERY_CONTRACT_COMMIT}^{{tree}}"]
        )
        != RECOVERY_CONTRACT_TREE
    ):
        raise LayerProbeAblationRecoveryError("recovery contract Git tree differs")
    _verify_runner_absent_at_contract(root)
    value = original._load_json(path, "recovery contract snapshot")
    if (
        value.get("scope") != recovery_contract.SCOPE
        or value.get("semantic_sha256")
        != EXPECTED_RECOVERY_CONTRACT_SEMANTIC_SHA256
        or _semantic(value) != EXPECTED_RECOVERY_CONTRACT_SEMANTIC_SHA256
    ):
        raise LayerProbeAblationRecoveryError(
            "recovery contract snapshot semantic differs"
        )
    try:
        raw_free._scan_raw_free(value)
    except raw_free.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationRecoveryError(str(error)) from error
    return value


def _verify_preserved_original_file_state(
    paths: original.LayerProbeArtifactPaths,
) -> None:
    """Verify the failed final bytes while allowing recovered evidence."""

    if paths != original.LayerProbeArtifactPaths.production(PROJECT_ROOT):
        raise LayerProbeAblationRecoveryError("original production paths differ")
    if paths.candidate_bundle.exists() or paths.candidate_bundle.is_symlink():
        raise LayerProbeAblationRecoveryError(
            "original candidate unexpectedly exists"
        )
    original_result_candidate = (
        PROJECT_ROOT / failure.RESULT_EVIDENCE_CANDIDATE_RELATIVE_PATH
    )
    if (
        original_result_candidate.exists()
        or original_result_candidate.is_symlink()
    ):
        raise LayerProbeAblationRecoveryError(
            "original result candidate unexpectedly exists"
        )
    if paths.final_bundle.is_symlink() or not paths.final_bundle.is_dir():
        raise LayerProbeAblationRecoveryError(
            "preserved original final bundle is missing"
        )
    if {entry.name for entry in paths.final_bundle.iterdir()} != {
        item["name"] for item in failure.PRESERVED_FILES
    }:
        raise LayerProbeAblationRecoveryError(
            "preserved original final inventory differs"
        )
    expected_by_name = {item["name"]: item for item in failure.PRESERVED_FILES}
    for path in (
        paths.final_marker,
        paths.final_checkpoint,
        paths.final_report,
    ):
        expected = expected_by_name[path.name]
        if (
            path.is_symlink()
            or not path.is_file()
            or path.stat().st_size != expected["size_bytes"]
            or sha256_file(path) != expected["file_sha256"]
        ):
            raise LayerProbeAblationRecoveryError(
                f"preserved original bytes differ: {path.name}"
            )


def corrected_validate_original_execution_provenance(
    value: Mapping[str, Any], project_root: Path = PROJECT_ROOT
) -> None:
    """Validate Git object IDs as SHA-1 and content digests as SHA-256."""

    if not isinstance(value, Mapping):
        raise LayerProbeAblationRecoveryError("original execution provenance differs")
    _require_exact_keys(
        value,
        {
            "implementation_files",
            "preregistration_commit_sha",
            "preregistration_tree_sha",
            "runner_commit_sha",
            "runner_tree_sha",
            "semantic_sha256",
            "status_at_attempt_start",
        },
        "original execution provenance",
    )
    if value.get("semantic_sha256") != _semantic(value):
        raise LayerProbeAblationRecoveryError(
            "original execution provenance semantic differs"
        )
    prereg_commit = _require_sha1(
        value.get("preregistration_commit_sha"), "preregistration commit"
    )
    prereg_tree = _require_sha1(
        value.get("preregistration_tree_sha"), "preregistration tree"
    )
    runner_commit = _require_sha1(value.get("runner_commit_sha"), "runner commit")
    runner_tree = _require_sha1(value.get("runner_tree_sha"), "runner tree")
    if (
        prereg_commit != original.PREREGISTRATION_COMMIT
        or prereg_tree != original.PREREGISTRATION_TREE
        or runner_commit != failure.RUNNER_COMMIT
        or runner_tree != failure.RUNNER_TREE
        or value.get("status_at_attempt_start") != "clean"
    ):
        raise LayerProbeAblationRecoveryError(
            "original execution provenance identity differs"
        )
    root = project_root.absolute()
    if original._git_text(root, ["rev-parse", f"{prereg_commit}^{{tree}}"]) != prereg_tree:
        raise LayerProbeAblationRecoveryError("original preregistration tree differs")
    if original._git_text(root, ["rev-parse", f"{runner_commit}^{{tree}}"]) != runner_tree:
        raise LayerProbeAblationRecoveryError("original runner tree differs")
    _assert_ancestor(root, prereg_commit, runner_commit, "original runner")
    files = value.get("implementation_files")
    if not isinstance(files, list) or len(files) != len(original.RUNNER_RELATIVE_PATHS):
        raise LayerProbeAblationRecoveryError(
            "original implementation inventory differs"
        )
    for item, relative in zip(files, original.RUNNER_RELATIVE_PATHS, strict=True):
        if not isinstance(item, Mapping):
            raise LayerProbeAblationRecoveryError(
                "original implementation entry differs"
            )
        _require_exact_keys(
            item,
            {"file_sha256", "relative_path", "size_bytes"},
            "original implementation entry",
        )
        digest = _require_sha256(item.get("file_sha256"), "runner file hash")
        payload = original._git_file_bytes(root, runner_commit, relative)
        if (
            item.get("relative_path") != relative
            or digest != hashlib.sha256(payload).hexdigest()
            or item.get("size_bytes") != len(payload)
        ):
            raise LayerProbeAblationRecoveryError(
                "original runner source binding differs"
            )


def _original_file_hashes(paths: original.LayerProbeArtifactPaths) -> dict[str, str]:
    return {
        "attempt": sha256_file(paths.final_marker),
        "checkpoint": sha256_file(paths.final_checkpoint),
        "report": sha256_file(paths.final_report),
    }


def _original_file_identity(
    paths: original.LayerProbeArtifactPaths,
) -> dict[str, tuple[int, int, int, int, str]]:
    result: dict[str, tuple[int, int, int, int, str]] = {}
    for name, path in {
        "attempt": paths.final_marker,
        "checkpoint": paths.final_checkpoint,
        "report": paths.final_report,
    }.items():
        stat = path.stat(follow_symlinks=False)
        result[name] = (
            stat.st_dev,
            stat.st_ino,
            stat.st_mtime_ns,
            stat.st_size,
            sha256_file(path),
        )
    return result


def verify_original_bundle_corrected(
    *,
    paths: original.LayerProbeArtifactPaths,
    policy: original.LayerProbeAblationPolicy,
    require_production: bool,
) -> tuple[OriginalBundleSummary, dict[str, Any]]:
    if not require_production:
        summary, report = original.verify_bundle_structural(
            paths=paths, policy=policy, require_production=False
        )
        return OriginalBundleSummary(
            marker_sha256=summary.marker_sha256,
            checkpoint_sha256=summary.checkpoint_sha256,
            checkpoint_size_bytes=summary.checkpoint_size_bytes,
            checkpoint_semantic_sha256=summary.checkpoint_semantic_sha256,
            report_sha256=summary.report_sha256,
            report_size_bytes=summary.report_size_bytes,
            report_semantic_sha256=summary.report_semantic_sha256,
        ), report

    if paths != original.LayerProbeArtifactPaths.production(PROJECT_ROOT):
        raise LayerProbeAblationRecoveryError("original production paths differ")
    _verify_preserved_original_file_state(paths)
    marker = original._load_json(paths.final_marker, "preserved original marker")
    report = original._load_json(paths.final_report, "preserved original report")
    original._validate_attempt(marker)
    original._validate_report_envelope(report, policy)
    if (
        canonical_json_bytes(marker.get("runtime_identity"))
        != canonical_json_bytes(report.get("runtime_identity"))
        or canonical_json_bytes(marker.get("execution_provenance"))
        != canonical_json_bytes(report.get("execution_provenance"))
    ):
        raise LayerProbeAblationRecoveryError(
            "preserved marker/report context differs"
        )
    provenance = report.get("execution_provenance")
    if not isinstance(provenance, Mapping):
        raise LayerProbeAblationRecoveryError(
            "preserved execution provenance is missing"
        )
    corrected_validate_original_execution_provenance(provenance, PROJECT_ROOT)
    current_contract = original_contract.verify_contract_file(PROJECT_ROOT)
    if (
        original_contract.contract_file_sha256(PROJECT_ROOT)
        != original.EXPECTED_CONTRACT_FILE_SHA256
    ):
        raise LayerProbeAblationRecoveryError("original contract file differs")
    original._validate_production_policy_against_contract(current_contract)
    _prior, runtime = probe.verify_probe_v2_metadata_context(PROJECT_ROOT)
    original._validate_runtime_against_contract(runtime, current_contract)
    if canonical_json_bytes(runtime) != canonical_json_bytes(
        report.get("runtime_identity")
    ):
        raise LayerProbeAblationRecoveryError("preserved runtime differs")
    if report.get("source_references") != current_contract.get("source_references"):
        raise LayerProbeAblationRecoveryError("preserved source references differ")
    _arrays, checkpoint_semantic = original.load_checkpoint(
        paths.final_checkpoint, policy
    )
    checkpoint = report.get("checkpoint")
    marker_reference = report.get("attempt_marker")
    expected_checkpoint = original._file_reference(
        paths.final_checkpoint,
        paths.final_checkpoint.relative_to(paths.project_root).as_posix(),
        semantic=checkpoint_semantic,
    )
    expected_marker = original._file_reference(
        paths.final_marker,
        paths.final_marker.relative_to(paths.project_root).as_posix(),
        semantic=marker["semantic_sha256"],
    )
    if checkpoint != expected_checkpoint or marker_reference != expected_marker:
        raise LayerProbeAblationRecoveryError(
            "preserved original file references differ"
        )
    return OriginalBundleSummary(
        marker_sha256=expected_marker["file_sha256"],
        checkpoint_sha256=expected_checkpoint["file_sha256"],
        checkpoint_size_bytes=expected_checkpoint["size_bytes"],
        checkpoint_semantic_sha256=checkpoint_semantic,
        report_sha256=sha256_file(paths.final_report),
        report_size_bytes=paths.final_report.stat().st_size,
        report_semantic_sha256=report["semantic_sha256"],
    ), report


def _validate_recovery_paths(
    paths: RecoveryArtifactPaths, *, require_production: bool
) -> None:
    values = tuple(getattr(paths, name) for name in paths.__dataclass_fields__)
    if any(not isinstance(path, Path) or not path.is_absolute() for path in values):
        raise LayerProbeAblationRecoveryError(
            "recovery paths must be absolute Path values"
        )
    for name, path in zip(paths.__dataclass_fields__, values, strict=True):
        original._assert_below_root(path, paths.project_root, f"recovery path {name}")
    if (
        paths.candidate_bundle.parent != paths.bundle_parent
        or paths.final_bundle.parent != paths.bundle_parent
        or paths.candidate_marker.parent != paths.candidate_bundle
        or paths.candidate_report.parent != paths.candidate_bundle
        or paths.final_marker.parent != paths.final_bundle
        or paths.final_report.parent != paths.final_bundle
        or paths.evidence_candidate.parent != paths.tracked_result_evidence.parent
    ):
        raise LayerProbeAblationRecoveryError("recovery path relationships differ")
    if require_production and paths != RecoveryArtifactPaths.production(PROJECT_ROOT):
        raise LayerProbeAblationRecoveryError("production recovery paths differ")


def _recovery_contract_reference(value: Mapping[str, Any]) -> dict[str, Any]:
    if value.get("semantic_sha256") != EXPECTED_RECOVERY_CONTRACT_SEMANTIC_SHA256:
        raise LayerProbeAblationRecoveryError("recovery contract semantic differs")
    return {
        "file_sha256": EXPECTED_RECOVERY_CONTRACT_FILE_SHA256,
        "relative_path": recovery_contract.CONTRACT_RELATIVE_PATH,
        "scope": recovery_contract.SCOPE,
        "semantic_sha256": EXPECTED_RECOVERY_CONTRACT_SEMANTIC_SHA256,
    }


def capture_recovery_provenance(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    if root.absolute() != PROJECT_ROOT.absolute():
        raise LayerProbeAblationRecoveryError("recovery project root differs")
    if original._git_text(
        root, ["status", "--porcelain=v1", "--untracked-files=all"]
    ):
        raise LayerProbeAblationRecoveryError(
            "recovery requires a clean Git status"
        )
    head = _require_sha1(original._git_text(root, ["rev-parse", "HEAD"]), "recovery commit")
    tree = _require_sha1(
        original._git_text(root, ["rev-parse", "HEAD^{tree}"]), "recovery tree"
    )
    _assert_ancestor(root, DESCENDANT_VERIFIER_COMMIT, head, "recovery runner")
    _verify_runner_absent_at_contract(root)
    if original._git_text(
        root, ["rev-parse", f"{DESCENDANT_VERIFIER_COMMIT}^{{tree}}"]
    ) != DESCENDANT_VERIFIER_TREE:
        raise LayerProbeAblationRecoveryError(
            "descendant verifier commit tree differs"
        )
    implementation: list[dict[str, Any]] = []
    for relative in RUNNER_RELATIVE_PATHS:
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise LayerProbeAblationRecoveryError(
                f"recovery runner file is missing: {relative}"
            )
        working = path.read_bytes()
        committed = original._git_file_bytes(root, head, relative)
        if working != committed:
            raise LayerProbeAblationRecoveryError(
                f"recovery runner differs from HEAD: {relative}"
            )
        implementation.append(
            {
                "file_sha256": hashlib.sha256(working).hexdigest(),
                "relative_path": relative,
                "size_bytes": len(working),
            }
        )
    return _with_semantic(
        {
            "contract_commit_sha1": RECOVERY_CONTRACT_COMMIT,
            "contract_tree_sha1": RECOVERY_CONTRACT_TREE,
            "descendant_verifier_commit_sha1": DESCENDANT_VERIFIER_COMMIT,
            "descendant_verifier_tree_sha1": DESCENDANT_VERIFIER_TREE,
            "implementation_files": implementation,
            "recovery_commit_sha1": head,
            "recovery_tree_sha1": tree,
            "status_at_recovery_start": "clean",
        }
    )


def validate_recovery_provenance(
    value: Mapping[str, Any], root: Path = PROJECT_ROOT
) -> None:
    if not isinstance(value, Mapping):
        raise LayerProbeAblationRecoveryError("recovery provenance must be an object")
    _require_exact_keys(
        value,
        {
            "contract_commit_sha1",
            "contract_tree_sha1",
            "descendant_verifier_commit_sha1",
            "descendant_verifier_tree_sha1",
            "implementation_files",
            "recovery_commit_sha1",
            "recovery_tree_sha1",
            "semantic_sha256",
            "status_at_recovery_start",
        },
        "recovery provenance",
    )
    if value.get("semantic_sha256") != _semantic(value):
        raise LayerProbeAblationRecoveryError("recovery provenance semantic differs")
    fixed = {
        "contract_commit_sha1": RECOVERY_CONTRACT_COMMIT,
        "contract_tree_sha1": RECOVERY_CONTRACT_TREE,
        "descendant_verifier_commit_sha1": DESCENDANT_VERIFIER_COMMIT,
        "descendant_verifier_tree_sha1": DESCENDANT_VERIFIER_TREE,
    }
    if any(_require_sha1(value.get(key), key) != expected for key, expected in fixed.items()):
        raise LayerProbeAblationRecoveryError("recovery prerequisite provenance differs")
    if (
        original._git_text(
            root, ["rev-parse", f"{RECOVERY_CONTRACT_COMMIT}^{{tree}}"]
        )
        != RECOVERY_CONTRACT_TREE
        or original._git_text(
            root, ["rev-parse", f"{DESCENDANT_VERIFIER_COMMIT}^{{tree}}"]
        )
        != DESCENDANT_VERIFIER_TREE
    ):
        raise LayerProbeAblationRecoveryError(
            "recovery prerequisite Git tree differs"
        )
    _assert_ancestor(
        root,
        RECOVERY_CONTRACT_COMMIT,
        DESCENDANT_VERIFIER_COMMIT,
        "descendant verifier",
    )
    _verify_runner_absent_at_contract(root)
    commit = _require_sha1(value.get("recovery_commit_sha1"), "recovery commit")
    tree = _require_sha1(value.get("recovery_tree_sha1"), "recovery tree")
    if (
        value.get("status_at_recovery_start") != "clean"
        or original._git_text(root, ["rev-parse", f"{commit}^{{tree}}"]) != tree
    ):
        raise LayerProbeAblationRecoveryError("recovery commit provenance differs")
    _assert_ancestor(root, DESCENDANT_VERIFIER_COMMIT, commit, "stored recovery")
    files = value.get("implementation_files")
    if not isinstance(files, list) or len(files) != len(RUNNER_RELATIVE_PATHS):
        raise LayerProbeAblationRecoveryError(
            "recovery implementation inventory differs"
        )
    for item, relative in zip(files, RUNNER_RELATIVE_PATHS, strict=True):
        if not isinstance(item, Mapping):
            raise LayerProbeAblationRecoveryError(
                "recovery implementation entry differs"
            )
        _require_exact_keys(
            item,
            {"file_sha256", "relative_path", "size_bytes"},
            "recovery implementation entry",
        )
        digest = _require_sha256(item.get("file_sha256"), "recovery file hash")
        payload = original._git_file_bytes(root, commit, relative)
        if (
            item.get("relative_path") != relative
            or item.get("size_bytes") != len(payload)
            or digest != hashlib.sha256(payload).hexdigest()
        ):
            raise LayerProbeAblationRecoveryError(
                "recovery implementation source binding differs"
            )


def build_production_context(
    root: Path = PROJECT_ROOT,
) -> RecoveryExecutionContext:
    contract_value = verify_recovery_contract_snapshot(root)
    _prior, runtime = probe.verify_probe_v2_metadata_context(root)
    provenance = capture_recovery_provenance(root)
    return RecoveryExecutionContext(contract_value, runtime, provenance)


def _attempt_value(
    context: RecoveryExecutionContext,
    original_hashes: Mapping[str, str],
) -> dict[str, Any]:
    return _with_semantic(
        {
            "artifact_namespace": ARTIFACT_NAMESPACE,
            "attempt_number": 1,
            "attempt_version": 2,
            "boundary": {
                "fit_refit_or_score_recalculation_allowed": False,
                "original_final_bundle_modification_allowed": False,
                "production_command_retry_allowed": False,
                "representation_metric_value_read_allowed_after_marker_fsync": True,
                "source_tensor_load_allowed": False,
            },
            "contract": _recovery_contract_reference(context.contract_value),
            "created_at_utc": datetime.now(timezone.utc)
            .isoformat(timespec="seconds")
            .replace("+00:00", "Z"),
            "original_bundle_file_sha256": dict(original_hashes),
            "recovery_provenance": json.loads(
                canonical_json_bytes(context.recovery_provenance)
            ),
            "runtime_identity": json.loads(canonical_json_bytes(context.runtime_identity)),
            "scope": ATTEMPT_SCOPE,
            "status": "aggregate_read_boundary_armed",
        }
    )


def _validate_attempt(value: Mapping[str, Any]) -> None:
    if not isinstance(value, Mapping):
        raise LayerProbeAblationRecoveryError("recovery marker must be an object")
    _require_exact_keys(
        value,
        {
            "artifact_namespace",
            "attempt_number",
            "attempt_version",
            "boundary",
            "contract",
            "created_at_utc",
            "original_bundle_file_sha256",
            "recovery_provenance",
            "runtime_identity",
            "scope",
            "semantic_sha256",
            "status",
        },
        "recovery marker",
    )
    if (
        value.get("artifact_namespace") != ARTIFACT_NAMESPACE
        or value.get("attempt_number") != 1
        or value.get("attempt_version") != 2
        or value.get("scope") != ATTEMPT_SCOPE
        or value.get("status") != "aggregate_read_boundary_armed"
        or value.get("semantic_sha256") != _semantic(value)
        or value.get("contract")
        != {
            "file_sha256": EXPECTED_RECOVERY_CONTRACT_FILE_SHA256,
            "relative_path": recovery_contract.CONTRACT_RELATIVE_PATH,
            "scope": recovery_contract.SCOPE,
            "semantic_sha256": EXPECTED_RECOVERY_CONTRACT_SEMANTIC_SHA256,
        }
        or value.get("boundary")
        != {
            "fit_refit_or_score_recalculation_allowed": False,
            "original_final_bundle_modification_allowed": False,
            "production_command_retry_allowed": False,
            "representation_metric_value_read_allowed_after_marker_fsync": True,
            "source_tensor_load_allowed": False,
        }
        or type(value.get("created_at_utc")) is not str
        or not value["created_at_utc"].endswith("Z")
        or not isinstance(value.get("recovery_provenance"), Mapping)
        or not isinstance(value.get("runtime_identity"), Mapping)
    ):
        raise LayerProbeAblationRecoveryError("recovery marker differs")
    hashes = value.get("original_bundle_file_sha256")
    if not isinstance(hashes, Mapping) or set(hashes) != {
        "attempt",
        "checkpoint",
        "report",
    }:
        raise LayerProbeAblationRecoveryError("recovery marker bundle hashes differ")
    for name, digest in hashes.items():
        _require_sha256(digest, f"recovery marker {name} hash")


def _begin_recovery_attempt(
    paths: RecoveryArtifactPaths,
    context: RecoveryExecutionContext,
    original_hashes: Mapping[str, str],
) -> dict[str, Any]:
    if paths.candidate_bundle.exists() or paths.candidate_bundle.is_symlink():
        raise LayerProbeAblationRecoveryError(
            "earlier recovery candidate blocks same-version retry"
        )
    paths.bundle_parent.mkdir(parents=True, exist_ok=True)
    original._fsync_directory(paths.bundle_parent.parent)
    try:
        paths.candidate_bundle.mkdir(mode=0o700)
    except FileExistsError:
        raise LayerProbeAblationRecoveryError(
            "earlier recovery candidate blocks same-version retry"
        ) from None
    original._fsync_directory(paths.bundle_parent)
    value = _attempt_value(context, original_hashes)
    original._write_exclusive(paths.candidate_marker, _json_bytes(value))
    actual = original._load_json(paths.candidate_marker, "recovery marker")
    _validate_attempt(actual)
    if canonical_json_bytes(actual) != canonical_json_bytes(value):
        raise LayerProbeAblationRecoveryError("persisted recovery marker differs")
    return actual


def _file_reference(
    path: Path, *, root: Path, semantic: str | None = None
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "file_sha256": sha256_file(path),
        "relative_path": path.relative_to(root).as_posix(),
        "size_bytes": path.stat().st_size,
    }
    if semantic is not None:
        result["semantic_sha256"] = semantic
    return result


def _original_summary_json(summary: OriginalBundleSummary) -> dict[str, Any]:
    return {
        "checkpoint_semantic_sha256": summary.checkpoint_semantic_sha256,
        "checkpoint_sha256": summary.checkpoint_sha256,
        "checkpoint_size_bytes": summary.checkpoint_size_bytes,
        "marker_sha256": summary.marker_sha256,
        "report_semantic_sha256": summary.report_semantic_sha256,
        "report_sha256": summary.report_sha256,
        "report_size_bytes": summary.report_size_bytes,
    }


def build_recovery_report(
    *,
    context: RecoveryExecutionContext,
    marker_reference: Mapping[str, Any],
    original_summary: OriginalBundleSummary,
) -> dict[str, Any]:
    value = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "attempt_marker": json.loads(canonical_json_bytes(marker_reference)),
        "boundaries": {
            "fit_refit_or_score_recalculated": False,
            "original_final_bundle_modified": False,
            "production_command_retried": False,
            "representation_metric_values_read_after_marker": True,
            "result_claim_accepted_by_recovery_alone": False,
            "source_tensor_loaded": False,
        },
        "contract": _recovery_contract_reference(context.contract_value),
        "corrected_validation": {
            "content_and_semantic_digest": "sha256-lowercase-64hex",
            "correction_exhaustive": True,
            "git_object_id": "sha1-lowercase-40hex",
            "original_bundle_structural_verification": "passed",
        },
        "original_bundle": _original_summary_json(original_summary),
        "recovery_provenance": json.loads(
            canonical_json_bytes(context.recovery_provenance)
        ),
        "report_version": 2,
        "runtime_identity": json.loads(canonical_json_bytes(context.runtime_identity)),
        "scope": REPORT_SCOPE,
        "status": "complete",
    }
    result = _with_semantic(value)
    try:
        raw_free._scan_raw_free(result)
    except raw_free.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationRecoveryError(str(error)) from error
    return result


def _validate_recovery_report(value: Mapping[str, Any]) -> None:
    if not isinstance(value, Mapping):
        raise LayerProbeAblationRecoveryError("recovery report must be an object")
    _require_exact_keys(
        value,
        {
            "artifact_namespace",
            "attempt_marker",
            "boundaries",
            "contract",
            "corrected_validation",
            "original_bundle",
            "recovery_provenance",
            "report_version",
            "runtime_identity",
            "scope",
            "semantic_sha256",
            "status",
        },
        "recovery report",
    )
    if (
        value.get("artifact_namespace") != ARTIFACT_NAMESPACE
        or value.get("report_version") != 2
        or value.get("scope") != REPORT_SCOPE
        or value.get("status") != "complete"
        or value.get("semantic_sha256") != _semantic(value)
        or value.get("contract")
        != {
            "file_sha256": EXPECTED_RECOVERY_CONTRACT_FILE_SHA256,
            "relative_path": recovery_contract.CONTRACT_RELATIVE_PATH,
            "scope": recovery_contract.SCOPE,
            "semantic_sha256": EXPECTED_RECOVERY_CONTRACT_SEMANTIC_SHA256,
        }
        or value.get("boundaries")
        != {
            "fit_refit_or_score_recalculated": False,
            "original_final_bundle_modified": False,
            "production_command_retried": False,
            "representation_metric_values_read_after_marker": True,
            "result_claim_accepted_by_recovery_alone": False,
            "source_tensor_loaded": False,
        }
        or value.get("corrected_validation")
        != {
            "content_and_semantic_digest": "sha256-lowercase-64hex",
            "correction_exhaustive": True,
            "git_object_id": "sha1-lowercase-40hex",
            "original_bundle_structural_verification": "passed",
        }
        or not isinstance(value.get("attempt_marker"), Mapping)
        or not isinstance(value.get("original_bundle"), Mapping)
        or not isinstance(value.get("recovery_provenance"), Mapping)
        or not isinstance(value.get("runtime_identity"), Mapping)
    ):
        raise LayerProbeAblationRecoveryError("recovery report envelope differs")
    try:
        raw_free._scan_raw_free(value)
    except raw_free.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationRecoveryError(str(error)) from error


def verify_recovery_bundle(
    *,
    paths: RecoveryArtifactPaths,
    context: RecoveryExecutionContext | None,
    original_summary: OriginalBundleSummary,
    require_production: bool,
) -> tuple[RecoveryBundleSummary, dict[str, Any]]:
    _validate_recovery_paths(paths, require_production=require_production)
    if paths.final_bundle.is_symlink() or not paths.final_bundle.is_dir():
        raise LayerProbeAblationRecoveryError("recovery final bundle is missing")
    if {entry.name for entry in paths.final_bundle.iterdir()} != {
        ATTEMPT_FILE_NAME,
        REPORT_FILE_NAME,
    }:
        raise LayerProbeAblationRecoveryError("recovery final inventory differs")
    marker = original._load_json(paths.final_marker, "recovery final marker")
    report = original._load_json(paths.final_report, "recovery final report")
    _validate_attempt(marker)
    _validate_recovery_report(report)
    marker_reference = report.get("attempt_marker")
    expected_marker = _file_reference(
        paths.final_marker,
        root=paths.project_root,
        semantic=marker["semantic_sha256"],
    )
    if marker_reference != expected_marker:
        raise LayerProbeAblationRecoveryError("recovery marker reference differs")
    if marker.get("original_bundle_file_sha256") != {
        "attempt": original_summary.marker_sha256,
        "checkpoint": original_summary.checkpoint_sha256,
        "report": original_summary.report_sha256,
    }:
        raise LayerProbeAblationRecoveryError(
            "recovery marker original bundle hashes differ"
        )
    if report.get("original_bundle") != _original_summary_json(original_summary):
        raise LayerProbeAblationRecoveryError("recovery original summary differs")
    if canonical_json_bytes(marker.get("runtime_identity")) != canonical_json_bytes(
        report.get("runtime_identity")
    ) or canonical_json_bytes(marker.get("recovery_provenance")) != canonical_json_bytes(
        report.get("recovery_provenance")
    ):
        raise LayerProbeAblationRecoveryError("recovery marker/report context differs")
    if context is not None:
        if (
            canonical_json_bytes(context.runtime_identity)
            != canonical_json_bytes(report.get("runtime_identity"))
            or canonical_json_bytes(context.recovery_provenance)
            != canonical_json_bytes(report.get("recovery_provenance"))
        ):
            raise LayerProbeAblationRecoveryError("recovery execution context differs")
    if require_production:
        contract_value = verify_recovery_contract_snapshot(PROJECT_ROOT)
        if report.get("contract") != _recovery_contract_reference(contract_value):
            raise LayerProbeAblationRecoveryError("recovery report contract differs")
        provenance = report.get("recovery_provenance")
        if not isinstance(provenance, Mapping):
            raise LayerProbeAblationRecoveryError("recovery provenance is missing")
        validate_recovery_provenance(provenance, PROJECT_ROOT)
        _prior, runtime = probe.verify_probe_v2_metadata_context(PROJECT_ROOT)
        if canonical_json_bytes(runtime) != canonical_json_bytes(
            report.get("runtime_identity")
        ):
            raise LayerProbeAblationRecoveryError("recovery runtime differs")
    return RecoveryBundleSummary(
        marker_sha256=expected_marker["file_sha256"],
        report_sha256=sha256_file(paths.final_report),
        report_size_bytes=paths.final_report.stat().st_size,
        report_semantic_sha256=report["semantic_sha256"],
    ), report


def _recovery_bundle_json(summary: RecoveryBundleSummary) -> dict[str, Any]:
    return {
        "marker_sha256": summary.marker_sha256,
        "report_semantic_sha256": summary.report_semantic_sha256,
        "report_sha256": summary.report_sha256,
        "report_size_bytes": summary.report_size_bytes,
    }


def build_recovered_evidence(
    *,
    recovery_paths: RecoveryArtifactPaths,
    original_paths: original.LayerProbeArtifactPaths,
    original_summary: OriginalBundleSummary,
    original_report: Mapping[str, Any],
    recovery_summary: RecoveryBundleSummary,
    recovery_report: Mapping[str, Any],
) -> dict[str, Any]:
    metrics = original_report.get("representation_metrics")
    if not isinstance(metrics, list) or len(metrics) != 2:
        raise LayerProbeAblationRecoveryError(
            "preserved representation metrics inventory differs"
        )
    marker = original._load_json(original_paths.final_marker, "original marker")
    recovery_marker = original._load_json(
        recovery_paths.final_marker, "recovery marker"
    )
    value = {
        "artifact_namespace": original.ARTIFACT_NAMESPACE,
        "boundaries": {
            "corrected_structural_recovery_verified": True,
            "fit_refit_or_score_recalculated_during_recovery": False,
            "official_test_rows_accessed": False,
            "original_prepublication_saved_parameter_strict_replay_recorded": True,
            "per_row_values_persisted": False,
            "post_recovery_read_only_strict_replay_completed": False,
            "post_recovery_read_only_strict_replay_required": True,
            "production_command_retried": False,
            "representation_or_hyperparameter_winner_selected": False,
            "source_tensor_loaded_during_recovery": False,
        },
        "contract": original_report["contract"],
        "evidence_version": 2,
        "execution_provenance": original_report["execution_provenance"],
        "local_bundle": {
            "attempt_marker": _file_reference(
                original_paths.final_marker,
                root=original_paths.project_root,
                semantic=marker["semantic_sha256"],
            ),
            "checkpoint": _file_reference(
                original_paths.final_checkpoint,
                root=original_paths.project_root,
                semantic=original_summary.checkpoint_semantic_sha256,
            ),
            "report": _file_reference(
                original_paths.final_report,
                root=original_paths.project_root,
                semantic=original_summary.report_semantic_sha256,
            ),
        },
        "recovery_bundle": {
            "attempt_marker": _file_reference(
                recovery_paths.final_marker,
                root=recovery_paths.project_root,
                semantic=recovery_marker["semantic_sha256"],
            ),
            "report": _file_reference(
                recovery_paths.final_report,
                root=recovery_paths.project_root,
                semantic=recovery_summary.report_semantic_sha256,
            ),
        },
        "recovery_contract": recovery_report["contract"],
        "recovery_provenance": recovery_report["recovery_provenance"],
        "representation_metrics": [original._metric_subset(item) for item in metrics],
        "runtime_identity": original_report["runtime_identity"],
        "scientific_role": "result_informed_validation_only_descriptive_ablation",
        "scope": EVIDENCE_SCOPE,
        "source_references": original_report["source_references"],
        "status": "structurally_recovered",
    }
    result = _with_semantic(value)
    try:
        raw_free._scan_raw_free(result)
    except raw_free.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationRecoveryError(str(error)) from error
    return result


def _publish_evidence(paths: RecoveryArtifactPaths, value: Mapping[str, Any]) -> None:
    paths.tracked_result_evidence.parent.mkdir(parents=True, exist_ok=True)
    original._fsync_directory(paths.tracked_result_evidence.parent.parent)
    if paths.evidence_candidate.exists() or paths.evidence_candidate.is_symlink():
        raise LayerProbeAblationRecoveryError(
            "earlier recovery evidence candidate blocks publication"
        )
    payload = _json_bytes(value)
    original._write_exclusive(paths.evidence_candidate, payload)
    candidate_stat = paths.evidence_candidate.stat(follow_symlinks=False)
    try:
        os.link(
            paths.evidence_candidate,
            paths.tracked_result_evidence,
            follow_symlinks=False,
        )
    except FileExistsError:
        raise LayerProbeAblationRecoveryError(
            "competing result evidence appeared"
        ) from None
    published = paths.tracked_result_evidence.stat(follow_symlinks=False)
    if (
        candidate_stat.st_dev != published.st_dev
        or candidate_stat.st_ino != published.st_ino
    ):
        raise LayerProbeAblationRecoveryError("published result evidence inode differs")
    original._fsync_directory(paths.tracked_result_evidence.parent)
    paths.evidence_candidate.unlink()
    original._fsync_directory(paths.tracked_result_evidence.parent)


def verify_recovered_evidence_structural(
    *,
    recovery_paths: RecoveryArtifactPaths,
    original_paths: original.LayerProbeArtifactPaths,
    policy: original.LayerProbeAblationPolicy,
    require_production: bool,
) -> RecoveredEvidenceSummary:
    original_summary, original_report = verify_original_bundle_corrected(
        paths=original_paths,
        policy=policy,
        require_production=require_production,
    )
    recovery_summary, recovery_report = verify_recovery_bundle(
        paths=recovery_paths,
        context=None,
        original_summary=original_summary,
        require_production=require_production,
    )
    evidence = original._load_json(
        recovery_paths.tracked_result_evidence, "recovered result evidence"
    )
    expected = build_recovered_evidence(
        recovery_paths=recovery_paths,
        original_paths=original_paths,
        original_summary=original_summary,
        original_report=original_report,
        recovery_summary=recovery_summary,
        recovery_report=recovery_report,
    )
    if canonical_json_bytes(evidence) != canonical_json_bytes(expected):
        raise LayerProbeAblationRecoveryError(
            "recovered result evidence content differs"
        )
    if recovery_paths.tracked_result_evidence.read_bytes() != _json_bytes(expected):
        raise LayerProbeAblationRecoveryError(
            "recovered result evidence formatting differs"
        )
    return RecoveredEvidenceSummary(
        file_sha256=sha256_file(recovery_paths.tracked_result_evidence),
        size_bytes=recovery_paths.tracked_result_evidence.stat().st_size,
        semantic_sha256=evidence["semantic_sha256"],
        original_bundle=original_summary,
        recovery_bundle=recovery_summary,
    )


def _inspect_recovery_state_shallow(
    paths: RecoveryArtifactPaths,
) -> Literal["start", "finalize_evidence", "skip"]:
    if paths.candidate_bundle.exists() or paths.candidate_bundle.is_symlink():
        raise LayerProbeAblationRecoveryError(
            "earlier recovery candidate blocks same-version retry"
        )
    if paths.evidence_candidate.exists() or paths.evidence_candidate.is_symlink():
        raise LayerProbeAblationRecoveryError(
            "earlier recovery evidence candidate requires inspection"
        )
    final = paths.final_bundle.exists() or paths.final_bundle.is_symlink()
    evidence = (
        paths.tracked_result_evidence.exists()
        or paths.tracked_result_evidence.is_symlink()
    )
    if not final and not evidence:
        return "start"
    if evidence and not final:
        raise LayerProbeAblationRecoveryError(
            "recovered evidence exists without recovery bundle"
        )
    if paths.final_bundle.is_symlink() or paths.tracked_result_evidence.is_symlink():
        raise LayerProbeAblationRecoveryError("recovery output cannot be a symlink")
    return "skip" if evidence else "finalize_evidence"


def run_recovery_transaction(
    *,
    recovery_paths: RecoveryArtifactPaths,
    original_paths: original.LayerProbeArtifactPaths,
    context: RecoveryExecutionContext | None,
    policy: original.LayerProbeAblationPolicy,
    require_production: bool,
    structural_verifier: Callable[..., tuple[OriginalBundleSummary, dict[str, Any]]]
    = verify_original_bundle_corrected,
    assert_unchanged: Callable[[], None] = lambda: None,
) -> RecoveryTransactionSummary:
    _validate_recovery_paths(recovery_paths, require_production=require_production)
    action = _inspect_recovery_state_shallow(recovery_paths)
    if action == "skip":
        evidence = verify_recovered_evidence_structural(
            recovery_paths=recovery_paths,
            original_paths=original_paths,
            policy=policy,
            require_production=require_production,
        )
        return RecoveryTransactionSummary("skip", evidence, True, False, False)
    if action == "finalize_evidence":
        assert_unchanged()
        original_summary, original_report = structural_verifier(
            paths=original_paths,
            policy=policy,
            require_production=require_production,
        )
        recovery_summary, recovery_report = verify_recovery_bundle(
            paths=recovery_paths,
            context=None,
            original_summary=original_summary,
            require_production=require_production,
        )
        value = build_recovered_evidence(
            recovery_paths=recovery_paths,
            original_paths=original_paths,
            original_summary=original_summary,
            original_report=original_report,
            recovery_summary=recovery_summary,
            recovery_report=recovery_report,
        )
        assert_unchanged()
        _publish_evidence(recovery_paths, value)
        evidence = verify_recovered_evidence_structural(
            recovery_paths=recovery_paths,
            original_paths=original_paths,
            policy=policy,
            require_production=require_production,
        )
        return RecoveryTransactionSummary(
            "finalize_evidence", evidence, True, False, False
        )
    if context is None:
        raise LayerProbeAblationRecoveryError(
            "fresh recovery requires an execution context"
        )
    original_identity_before = _original_file_identity(original_paths)
    original_hashes_before = {
        name: identity[-1] for name, identity in original_identity_before.items()
    }
    assert_unchanged()
    marker = _begin_recovery_attempt(
        recovery_paths, context, original_hashes_before
    )
    assert_unchanged()
    # Full report metric validation is intentionally after durable marker fsync.
    original_summary, original_report = structural_verifier(
        paths=original_paths,
        policy=policy,
        require_production=require_production,
    )
    if _original_file_identity(original_paths) != original_identity_before:
        raise LayerProbeAblationRecoveryError(
            "original final bundle changed during structural recovery"
        )
    marker_reference = _file_reference(
        recovery_paths.candidate_marker,
        root=recovery_paths.project_root,
        semantic=marker["semantic_sha256"],
    )
    marker_reference["relative_path"] = recovery_paths.final_marker.relative_to(
        recovery_paths.project_root
    ).as_posix()
    report = build_recovery_report(
        context=context,
        marker_reference=marker_reference,
        original_summary=original_summary,
    )
    original._write_exclusive(recovery_paths.candidate_report, _json_bytes(report))
    assert_unchanged()
    if recovery_paths.final_bundle.exists() or recovery_paths.final_bundle.is_symlink():
        raise LayerProbeAblationRecoveryError(
            "recovery final bundle appeared before publication"
        )
    original._rename_directory_no_replace(
        recovery_paths.candidate_bundle, recovery_paths.final_bundle
    )
    original._fsync_directory(recovery_paths.bundle_parent)
    recovery_summary, recovery_report = verify_recovery_bundle(
        paths=recovery_paths,
        context=context,
        original_summary=original_summary,
        require_production=require_production,
    )
    value = build_recovered_evidence(
        recovery_paths=recovery_paths,
        original_paths=original_paths,
        original_summary=original_summary,
        original_report=original_report,
        recovery_summary=recovery_summary,
        recovery_report=recovery_report,
    )
    _publish_evidence(recovery_paths, value)
    if _original_file_identity(original_paths) != original_identity_before:
        raise LayerProbeAblationRecoveryError(
            "original final bundle changed during evidence recovery"
        )
    evidence = verify_recovered_evidence_structural(
        recovery_paths=recovery_paths,
        original_paths=original_paths,
        policy=policy,
        require_production=require_production,
    )
    return RecoveryTransactionSummary("run", evidence, True, False, False)


def run_synthetic_recovery_transaction(
    *,
    recovery_paths: RecoveryArtifactPaths,
    original_paths: original.LayerProbeArtifactPaths,
    context: RecoveryExecutionContext,
    policy: original.LayerProbeAblationPolicy,
    structural_verifier: Callable[..., tuple[OriginalBundleSummary, dict[str, Any]]]
    = verify_original_bundle_corrected,
) -> RecoveryTransactionSummary:
    return run_recovery_transaction(
        recovery_paths=recovery_paths,
        original_paths=original_paths,
        context=context,
        policy=policy,
        require_production=False,
        structural_verifier=structural_verifier,
    )


def run_production_recovery(
    root: Path = PROJECT_ROOT,
) -> RecoveryTransactionSummary:
    if root.absolute() != PROJECT_ROOT.absolute():
        raise LayerProbeAblationRecoveryError("production recovery root differs")
    recovery_paths = RecoveryArtifactPaths.production(root)
    original_paths = original.LayerProbeArtifactPaths.production(root)
    action = _inspect_recovery_state_shallow(recovery_paths)
    if action == "start":
        # This pre-output state check is deliberately before the recovery
        # marker; it does not traverse representation metric objects.
        failure.inspect_preserved_failure_state(root)
        context = build_production_context(root)
        expected_provenance = context.recovery_provenance
    elif action == "finalize_evidence":
        context = None
        stored_report = original._load_json(
            recovery_paths.final_report, "stored recovery report"
        )
        _validate_recovery_report(stored_report)
        stored_provenance = stored_report.get("recovery_provenance")
        if not isinstance(stored_provenance, Mapping):
            raise LayerProbeAblationRecoveryError(
                "stored recovery provenance is missing"
            )
        validate_recovery_provenance(stored_provenance, root)
        expected_provenance = stored_provenance
    else:
        context = None
        expected_provenance = None

    def assert_unchanged() -> None:
        if expected_provenance is None:
            return
        if original._git_text(root, ["rev-parse", "HEAD"]) != expected_provenance[
            "recovery_commit_sha1"
        ]:
            raise LayerProbeAblationRecoveryError("Git HEAD changed during recovery")
        if original._git_text(
            root, ["status", "--porcelain=v1", "--untracked-files=all"]
        ):
            raise LayerProbeAblationRecoveryError(
                "Git status changed during recovery"
            )
        verify_recovery_contract_snapshot(root)
        for item in expected_provenance["implementation_files"]:
            if sha256_file(root / item["relative_path"]) != item["file_sha256"]:
                raise LayerProbeAblationRecoveryError(
                    "recovery source changed during recovery"
                )

    return run_recovery_transaction(
        recovery_paths=recovery_paths,
        original_paths=original_paths,
        context=context,
        policy=original.PRODUCTION_POLICY,
        require_production=True,
        assert_unchanged=assert_unchanged,
    )


def verify_production_recovery_input(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Metadata-only preflight that never traverses representation metric values."""

    if root.absolute() != PROJECT_ROOT.absolute():
        raise LayerProbeAblationRecoveryError("production recovery root differs")
    contract_value = verify_recovery_contract_snapshot(root)
    failure.inspect_preserved_failure_state(root)
    context = build_production_context(root)
    paths = RecoveryArtifactPaths.production(root)
    action = _inspect_recovery_state_shallow(paths)
    return {
        "contract_file_sha256": EXPECTED_RECOVERY_CONTRACT_FILE_SHA256,
        "contract_semantic_sha256": contract_value["semantic_sha256"],
        "recovery_provenance": context.recovery_provenance,
        "resume_action": action,
    }


def verify_production_recovery_structural(
    root: Path = PROJECT_ROOT,
) -> RecoveredEvidenceSummary:
    return verify_recovered_evidence_structural(
        recovery_paths=RecoveryArtifactPaths.production(root),
        original_paths=original.LayerProbeArtifactPaths.production(root),
        policy=original.PRODUCTION_POLICY,
        require_production=True,
    )


def strict_replay_recovered_result(
    *,
    recovery_paths: RecoveryArtifactPaths,
    original_paths: original.LayerProbeArtifactPaths,
    dataset: probe.ProbeDataset,
    policy: original.LayerProbeAblationPolicy,
    require_production: bool,
) -> OriginalBundleSummary:
    evidence = verify_recovered_evidence_structural(
        recovery_paths=recovery_paths,
        original_paths=original_paths,
        policy=policy,
        require_production=require_production,
    )
    original_summary, report = verify_original_bundle_corrected(
        paths=original_paths,
        policy=policy,
        require_production=require_production,
    )
    if evidence.original_bundle != original_summary:
        raise LayerProbeAblationRecoveryError(
            "strict replay original summary differs"
        )
    if report.get("dataset") != original.build_dataset_anchor(dataset, policy):
        raise LayerProbeAblationRecoveryError("strict replay dataset anchor differs")
    arrays, _semantic_hash = original.load_checkpoint(
        original_paths.final_checkpoint, policy
    )
    replayed = original.rebuild_layer_probe_run_without_fit(
        arrays=arrays, dataset=dataset, policy=policy
    )
    marker = original._load_json(original_paths.final_marker, "original marker")
    context = original.LayerProbeExecutionContext(
        contract_value=(
            original_contract.verify_contract_file(PROJECT_ROOT)
            if require_production
            else {
                "semantic_sha256": original.EXPECTED_CONTRACT_SEMANTIC_SHA256,
                "source_references": report["source_references"],
            }
        ),
        runtime_identity=report["runtime_identity"],
        execution_provenance=report["execution_provenance"],
    )
    expected = original.build_report(
        run=replayed,
        dataset=dataset,
        policy=policy,
        context=context,
        marker_reference=original._file_reference(
            original_paths.final_marker,
            original_paths.final_marker.relative_to(
                original_paths.project_root
            ).as_posix(),
            semantic=marker["semantic_sha256"],
        ),
        checkpoint_path=original_paths.final_checkpoint,
        final_checkpoint_path=original_paths.final_checkpoint,
        project_root=original_paths.project_root,
    )
    if canonical_json_bytes(expected) != canonical_json_bytes(report):
        raise LayerProbeAblationRecoveryError(
            "post-recovery saved-parameter strict replay differs"
        )
    return original_summary


def strict_replay_production_recovered_result(
    root: Path = PROJECT_ROOT,
) -> OriginalBundleSummary:
    recovery_paths = RecoveryArtifactPaths.production(root)
    original_paths = original.LayerProbeArtifactPaths.production(root)
    # Structural evidence must pass before the source feature tensor is loaded.
    verify_production_recovery_structural(root)
    dataset = probe.verify_production_probe_context(root).dataset
    return strict_replay_recovered_result(
        recovery_paths=recovery_paths,
        original_paths=original_paths,
        dataset=dataset,
        policy=original.PRODUCTION_POLICY,
        require_production=True,
    )
