"""Record the fail-closed Phase 12 post-publication verifier failure.

This module is intentionally stdlib-only.  It hashes and validates the
preserved local marker/checkpoint/report without decoding Safetensors or
reading any representation metric value.  The terminal failure happened after
the final bundle was published and before the tracked result evidence existed.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import subprocess
from typing import Any, Mapping, Sequence

from agent_tool_reliability.evaluation import unified_eval_harness as common


PROJECT_ROOT = Path(__file__).resolve().parents[3]
FAILURE_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase12_qwen3_1_7b_layer_probe_ablation_failure.v1.json"
)
FINAL_BUNDLE_RELATIVE_PATH = (
    "experiments/local/phase12/qwen3_1_7b/layer_probe_ablation_v1"
)
CANDIDATE_BUNDLE_RELATIVE_PATH = (
    "experiments/local/phase12/qwen3_1_7b/.layer_probe_ablation_v1.candidate"
)
RESULT_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase12_qwen3_1_7b_layer_probe_ablation.v1.json"
)
RESULT_EVIDENCE_CANDIDATE_RELATIVE_PATH = (
    "experiments/manifests/"
    ".phase12_qwen3_1_7b_layer_probe_ablation.v1.json.candidate"
)

RUNNER_COMMIT = "61d20bbc346a85df273bcce02db779fc03b33764"
RUNNER_TREE = "54c5d54d39a86665371a0eb44af5a9bf7b312a30"
CONTRACT_FILE_SHA256 = (
    "abb929554b2db03b01d95c2c1b8d2e8a645f22e2b6c831e0840b6aeef458e84b"
)
CONTRACT_SEMANTIC_SHA256 = (
    "619417344c9b4bc42e45257931ca84180056f0c58e52e7b28bd3b8eac5e073f5"
)
RUNNER_FILES = (
    {
        "relative_path": "scripts/run_layer_probe_ablation.py",
        "file_sha256": (
            "3a10eae703452f716336a04ced2d8a00e3007eef597cf2672be00d9673ad9de3"
        ),
        "size_bytes": 6979,
    },
    {
        "relative_path": (
            "src/agent_tool_reliability/models/layer_probe_ablation.py"
        ),
        "file_sha256": (
            "f4fb7c384ddb26edaf95f4a9c57b3b8f1fd99c4cadbec0427839303e7b458b39"
        ),
        "size_bytes": 93037,
    },
)
PRESERVED_FILES = (
    {
        "name": "attempt.v1.json",
        "file_sha256": (
            "94a39bccacf521ffe995a7d04b3af2c6891c5b0e320b963eff75744bf1f4d732"
        ),
        "semantic_sha256": (
            "f0bd7d3f2716e79e2147d15fc5efff2d2d7a365a4573fb2a90ed5947d89e2ba7"
        ),
        "size_bytes": 2746,
    },
    {
        "name": "checkpoint.v1.safetensors",
        "file_sha256": (
            "0971b8aa0d99a8cb4655746bc80c617ba1c60d9caedc0f6b146822b7aeac868d"
        ),
        "size_bytes": 132424,
    },
    {
        "name": "report.v1.json",
        "file_sha256": (
            "a790971a8617f4e7356d7626c19f74f13ec5f347963b5a370be0f2e828578c44"
        ),
        "semantic_sha256": (
            "75aa04bf94dea0de7a27f19ecda824162915e501b4d62e58ca4a584c02a84162"
        ),
        "size_bytes": 13006,
    },
)

SCOPE = "phase12-qwen3-single-layer-probe-ablation-terminal-failure-v1"
EXPECTED_ERROR = "runner commit must be a lowercase SHA-256"
SHA1 = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")


class LayerProbeAblationFailureError(RuntimeError):
    """The preserved failure state or its raw-free evidence differs."""


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _semantic(value: Mapping[str, Any]) -> str:
    payload = {key: child for key, child in value.items() if key != "semantic_sha256"}
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = json.loads(_canonical(value).decode("utf-8"))
    result["semantic_sha256"] = _semantic(result)
    return result


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path, label: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise LayerProbeAblationFailureError(f"{label} is missing or a symlink")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise LayerProbeAblationFailureError(
            f"{label} is not strict JSON: {type(error).__name__}"
        ) from None
    if type(value) is not dict:
        raise LayerProbeAblationFailureError(f"{label} must be an object")
    return value


def _run_git(
    root: Path, arguments: Sequence[str], *, check: bool = True
) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            ["git", *arguments],
            cwd=root,
            check=check,
            capture_output=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise LayerProbeAblationFailureError("Git provenance lookup failed") from error


def _git_text(root: Path, arguments: Sequence[str]) -> str:
    result = _run_git(root, arguments)
    if result.stderr:
        raise LayerProbeAblationFailureError("Git provenance lookup wrote stderr")
    try:
        return result.stdout.decode("utf-8").rstrip("\n")
    except UnicodeDecodeError as error:
        raise LayerProbeAblationFailureError("Git provenance is not UTF-8") from error


def _git_file(root: Path, commit: str, relative_path: str) -> bytes:
    result = _run_git(root, ["show", f"{commit}:{relative_path}"])
    if result.stderr:
        raise LayerProbeAblationFailureError("Git file lookup wrote stderr")
    return result.stdout


def _validate_json_semantic(value: Mapping[str, Any], expected: str, label: str) -> None:
    if value.get("semantic_sha256") != expected or _semantic(value) != expected:
        raise LayerProbeAblationFailureError(f"{label} semantic differs")


def inspect_preserved_failure_state(
    root: Path = PROJECT_ROOT,
) -> dict[str, Any]:
    """Inspect preserved failure inputs without replaying later output absence.

    The committed failure evidence binds that result evidence was absent at the
    failure boundary.  A later verifier-only recovery may validly publish that
    path, so current result-evidence absence is not a permanent prerequisite.
    Metric objects are still never traversed here.
    """

    if root.absolute() != PROJECT_ROOT.absolute():
        raise LayerProbeAblationFailureError("production project root differs")
    candidate = root / CANDIDATE_BUNDLE_RELATIVE_PATH
    final = root / FINAL_BUNDLE_RELATIVE_PATH
    result_candidate = root / RESULT_EVIDENCE_CANDIDATE_RELATIVE_PATH
    if candidate.exists() or candidate.is_symlink():
        raise LayerProbeAblationFailureError("candidate bundle unexpectedly exists")
    if final.is_symlink() or not final.is_dir():
        raise LayerProbeAblationFailureError("preserved final bundle is missing")
    if result_candidate.exists() or result_candidate.is_symlink():
        raise LayerProbeAblationFailureError(
            "result evidence candidate unexpectedly exists"
        )
    if {entry.name for entry in final.iterdir()} != {
        item["name"] for item in PRESERVED_FILES
    }:
        raise LayerProbeAblationFailureError("preserved final inventory differs")
    file_references: list[dict[str, Any]] = []
    loaded_json: dict[str, dict[str, Any]] = {}
    for spec in PRESERVED_FILES:
        path = final / spec["name"]
        if path.is_symlink() or not path.is_file():
            raise LayerProbeAblationFailureError("preserved file is missing or a symlink")
        if path.stat().st_size != spec["size_bytes"] or _sha256_file(path) != spec[
            "file_sha256"
        ]:
            raise LayerProbeAblationFailureError(
                f"preserved file bytes differ: {spec['name']}"
            )
        reference = {
            "file_sha256": spec["file_sha256"],
            "relative_path": path.relative_to(root).as_posix(),
            "size_bytes": spec["size_bytes"],
        }
        semantic = spec.get("semantic_sha256")
        if semantic is not None:
            value = _load_json(path, spec["name"])
            _validate_json_semantic(value, semantic, spec["name"])
            loaded_json[spec["name"]] = value
            reference["semantic_sha256"] = semantic
        file_references.append(reference)

    marker = loaded_json["attempt.v1.json"]
    report = loaded_json["report.v1.json"]
    metrics = report.get("representation_metrics")
    boundaries = report.get("boundaries")
    provenance = report.get("execution_provenance")
    if (
        marker.get("scope")
        != "phase12-qwen3-single-layer-probe-ablation-attempt-v1"
        or marker.get("status") != "numeric_boundary_armed"
        or report.get("scope")
        != "phase12-qwen3-single-layer-probe-ablation-report-v1"
        or report.get("status") != "complete"
        or not isinstance(metrics, list)
        or len(metrics) != 2
        or boundaries
        != {
            "causal_or_mechanistic_claim_made": False,
            "final_refit_performed": False,
            "official_test_rows_accessed": False,
            "per_row_values_persisted": False,
            "representation_or_policy_winner_selected": False,
            "saved_parameter_strict_replay_completed_before_publish": True,
        }
        or not isinstance(provenance, Mapping)
        or provenance.get("runner_commit_sha") != RUNNER_COMMIT
        or provenance.get("runner_tree_sha") != RUNNER_TREE
        or provenance.get("status_at_attempt_start") != "clean"
        or marker.get("execution_provenance") != provenance
    ):
        raise LayerProbeAblationFailureError("preserved report envelope differs")
    # Deliberately do not traverse or copy either metric object.

    if _git_text(root, ["rev-parse", f"{RUNNER_COMMIT}^{{tree}}"]) != RUNNER_TREE:
        raise LayerProbeAblationFailureError("runner Git tree differs")
    implementation = provenance.get("implementation_files")
    if not isinstance(implementation, list) or len(implementation) != 2:
        raise LayerProbeAblationFailureError("runner implementation inventory differs")
    for expected, observed in zip(RUNNER_FILES, implementation, strict=True):
        payload = _git_file(root, RUNNER_COMMIT, expected["relative_path"])
        if (
            observed != expected
            or len(payload) != expected["size_bytes"]
            or hashlib.sha256(payload).hexdigest() != expected["file_sha256"]
        ):
            raise LayerProbeAblationFailureError("runner Git source binding differs")
    core_source = _git_file(
        root,
        RUNNER_COMMIT,
        "src/agent_tool_reliability/models/layer_probe_ablation.py",
    ).decode("utf-8")
    if (
        'SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")' not in core_source
        or 'head = _require_sha256(value.get("runner_commit_sha"), "runner commit")'
        not in core_source
        or 'raise LayerProbeAblationError(f"{label} must be a lowercase SHA-256")'
        not in core_source
        or SHA1.fullmatch(RUNNER_COMMIT) is None
        or SHA256.fullmatch(RUNNER_COMMIT) is not None
    ):
        raise LayerProbeAblationFailureError("Git hash validator diagnosis differs")
    return {
        "boundaries": deepcopy(boundaries),
        "execution_provenance": deepcopy(dict(provenance)),
        "file_references": file_references,
        "marker_semantic_sha256": marker["semantic_sha256"],
        "report_metric_entry_count": len(metrics),
        "report_semantic_sha256": report["semantic_sha256"],
    }


def build_failure_evidence(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    state = inspect_preserved_failure_state(root)
    value = {
        "boundaries": {
            "candidate_or_final_bytes_modified": False,
            "metric_values_read_or_interpreted": False,
            "model_generation_or_tool_operation_performed": False,
            "numeric_tensor_decoded_by_failure_recorder": False,
            "official_test_rows_accessed": False,
            "production_command_retried": False,
            "result_claim_accepted": False,
        },
        "contract": {
            "file_sha256": CONTRACT_FILE_SHA256,
            "relative_path": (
                "configs/ablations/"
                "qwen3_1_7b_single_layer_probe_validation.v1.json"
            ),
            "semantic_sha256": CONTRACT_SEMANTIC_SHA256,
        },
        "diagnosis": {
            "correction_scope_allowed": (
                "distinguish_40_hex_git_object_sha1_from_64_hex_content_sha256"
            ),
            "failure_kind": "git_object_hash_algorithm_validation_mismatch",
            "git_commit_observed_hex_length": len(RUNNER_COMMIT),
            "numeric_or_scientific_rule_change_allowed": False,
            "validator_expected_hex_length": 64,
        },
        "failure": {
            "error_message_exact": EXPECTED_ERROR,
            "error_message_sha256": hashlib.sha256(
                EXPECTED_ERROR.encode("utf-8")
            ).hexdigest(),
            "stage": "after_final_publish_before_tracked_result_evidence",
        },
        "failure_version": 1,
        "preserved_local_bundle": {
            "candidate_bundle_absent": True,
            "files": state["file_references"],
            "final_bundle_relative_path": FINAL_BUNDLE_RELATIVE_PATH,
            "report_metric_entry_count_without_value_read": state[
                "report_metric_entry_count"
            ],
            "result_evidence_absent": True,
            "result_evidence_candidate_absent": True,
        },
        "runner_execution_provenance": state["execution_provenance"],
        "scope": SCOPE,
        "status": "terminal_failure_preserved",
    }
    result = _with_semantic(value)
    try:
        common._scan_raw_free(result)
    except common.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationFailureError(str(error)) from error
    return result


def validate_failure_evidence(
    value: Mapping[str, Any], root: Path = PROJECT_ROOT
) -> None:
    if type(value) is not dict:
        raise LayerProbeAblationFailureError("failure evidence must be an object")
    if value.get("semantic_sha256") != _semantic(value):
        raise LayerProbeAblationFailureError("failure evidence semantic differs")
    try:
        common._scan_raw_free(value)
    except common.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationFailureError(str(error)) from error
    expected = build_failure_evidence(root)
    if _canonical(value) != _canonical(expected):
        raise LayerProbeAblationFailureError("failure evidence content differs")


def write_failure_evidence(root: Path = PROJECT_ROOT) -> Path:
    if root.absolute() != PROJECT_ROOT.absolute():
        raise LayerProbeAblationFailureError("failure writer root differs")
    output = root / FAILURE_EVIDENCE_RELATIVE_PATH
    if output.exists() or output.is_symlink():
        raise LayerProbeAblationFailureError("failure evidence already exists")
    if _git_text(root, ["rev-parse", "HEAD"]) != RUNNER_COMMIT:
        raise LayerProbeAblationFailureError(
            "failure evidence must be authored before leaving the runner commit"
        )
    payload = _canonical(build_failure_evidence(root)) + b"\n"
    try:
        common._publish_no_clobber(output, payload, root)
    except common.UnifiedEvalHarnessError as error:
        raise LayerProbeAblationFailureError(str(error)) from error
    return output


def verify_failure_evidence_file(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    output = root / FAILURE_EVIDENCE_RELATIVE_PATH
    value = _load_json(output, "layer ablation failure evidence")
    validate_failure_evidence(value, root)
    expected = _canonical(build_failure_evidence(root)) + b"\n"
    if output.read_bytes() != expected:
        raise LayerProbeAblationFailureError("failure evidence formatting differs")
    return value
