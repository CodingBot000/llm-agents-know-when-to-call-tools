"""Preregister the Phase 9 ToolFailBench risk-aware holdout experiment."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
from tempfile import NamedTemporaryFile
from typing import Any, Mapping

from agent_tool_reliability.evaluation import (
    toolfailbench_routing_pilot_contract as pilot_contract,
    toolfailbench_source_contract as source_contract,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_RELATIVE_PATH = (
    "configs/external_validation/toolfailbench_risk_aware_holdout.v1.json"
)
SOURCE_MANIFEST_RELATIVE_PATH = "data/manifests/toolfailbench_source.v1.json"
SOURCE_INDEX_RELATIVE_PATH = "data/processed/toolfailbench_source.v1/index.v1.json"
PILOT_CONTRACT_RELATIVE_PATH = (
    "configs/external_validation/toolfailbench_routing_pilot.v1.json"
)
PILOT_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase8_qwen3_1_7b_toolfailbench_routing_pilot.v2.json"
)
PROBE_CHECKPOINT_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/checkpoint.v2.safetensors"
)
PROBE_REPORT_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/report.v2.json"
)
PROBE_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/phase1h_qwen3_1_7b_linear_probe.v2.json"
)
MATERIALIZATION_ROOT_RELATIVE_PATH = (
    "experiments/local/phase9/qwen3_1_7b/"
    "toolfailbench_risk_aware_holdout_materialization_v1"
)
MATERIALIZATION_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase9_qwen3_1_7b_toolfailbench_risk_aware_holdout_materialization.v1.json"
)
EVALUATION_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase9/qwen3_1_7b/"
    ".toolfailbench_risk_aware_holdout_evaluation_v1.candidate"
)
EVALUATION_FINAL_RELATIVE_PATH = (
    "experiments/local/phase9/qwen3_1_7b/"
    "toolfailbench_risk_aware_holdout_evaluation_v1"
)
EVALUATION_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase9_qwen3_1_7b_toolfailbench_risk_aware_holdout.v1.json"
)
SCOPE = "phase9-toolfailbench-risk-aware-holdout-v1"
PREDECESSOR_COMMIT = "82e833a3aeab42a064c8ae44e5914c9655c2de4a"
PREDECESSOR_TREE = "ace60133bbd438b09e1cc6c66c23565a5c18561e"
EXPECTED_HOLDOUT_ROWS = 959
DOMAINS = ("cybersecurity", "finance", "legal", "medical", "real_estate")
FAILURE_MODES = ("control", "output_fabrication", "result_ignore", "tool_skip")
EXPECTED_DOMAIN_COUNTS = {
    "cybersecurity": 192,
    "finance": 191,
    "legal": 192,
    "medical": 192,
    "real_estate": 192,
}
EXPECTED_MODE_COUNTS = {
    "control": 240,
    "output_fabrication": 240,
    "result_ignore": 239,
    "tool_skip": 240,
}
EXPECTED_CELL_COUNTS = {
    f"{domain}|{mode}": (
        47 if domain == "finance" and mode == "result_ignore" else 48
    )
    for domain in DOMAINS
    for mode in FAILURE_MODES
}
HOLDOUT_IDS_SHA256 = "b28308b4de7a863b41e1f5e8d1cd9bc232fc1b6a791500bf3920bd9d6f1af5dc"
HOLDOUT_RECORDS_SHA256 = "643cf1e5f30924a15608d1ccab6a62e537fae6998eb2b223bd6f006625e27c05"
AUTHORING_IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_toolfailbench_risk_aware_holdout.py",
    "src/agent_tool_reliability/evaluation/"
    "toolfailbench_risk_aware_holdout_contract.py",
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/run_toolfailbench_risk_aware_holdout.py",
    "src/agent_tool_reliability/agent/toolfailbench_risk_aware_holdout.py",
)
REFERENCE_FILES = {
    SOURCE_MANIFEST_RELATIVE_PATH: (
        "714e1096a9e1bbe9d16ca0c4d3c934158c796589639b61861dee995a9606ecf7",
        "ad9afb90ff91d3f0b02315220d659bff9a544a64d11a82521626ec14b6a17393",
    ),
    SOURCE_INDEX_RELATIVE_PATH: (
        "6e8333f18dfb8413b7ebb12fffba82565a6f64e2f13778ef5070350416471d65",
        "2d24951f152be765b116c9b3bb45b711464355cf4648579f676060c836c35516",
    ),
    PILOT_CONTRACT_RELATIVE_PATH: (
        "c789746baa8089d79f6ffb8341ac77cf8b06b84a810eb7e87507772c44de8d76",
        "b1e458bd980f8e3ac2809a0125e364fbe184dacbea605fbd73dcb8483f185fa7",
    ),
    PILOT_EVIDENCE_RELATIVE_PATH: (
        "bbf1610c5f0ace9e81860801d5d4adda4be505b013cc942584c0677d1c7634d9",
        "073d9059b04f1a96bea0fdc2347b424d157104e5260edfbee0d55de93d5caaac",
    ),
    PROBE_CHECKPOINT_RELATIVE_PATH: (
        "9b596fbdaff432b2af0eb8003c475f59956765fb3b659961a41dc6171bf50d9b",
        None,
    ),
    PROBE_REPORT_RELATIVE_PATH: (
        "a15109cb52abdaae5ea35fb1ec9951055284c5f30e46bf35d113dd5d60f764f2",
        "84c5f85179cb3ce23802b9eed43934d3c1594e6a60aa47a2f9d33467451c6771",
    ),
    PROBE_EVIDENCE_RELATIVE_PATH: (
        "0a39dab65f85bd1e98431a673a4c4ba1b2a9090e5ba22d92a11493e83deec1b7",
        "01895289a1f1d643c28b972213e8291cd1a9d096c5064a4dadf143e9212cf504",
    ),
    "pyproject.toml": (
        "c206f871e27d5969efce362badc5d00cee496bca1da8b15ab2e64abae8558b88",
        None,
    ),
    "uv.lock": (
        "0f5ce05a5a8ff29e2645d9b1d3277e5366e117e5ee0a82ed4beb9544dd78ad18",
        None,
    ),
    "environments/probe_v2/pyproject.toml": (
        "0245afb766398c6adf2d084e6f53daef2a51df28d587e29ff4a276d48e9ae15c",
        None,
    ),
    "environments/probe_v2/uv.lock": (
        "03de3dced4afb3bc5fd618310e55fb603c769040540c0db5909d9fb8dea7beaa",
        None,
    ),
    "environments/probe_v2/.python-version": (
        "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5",
        None,
    ),
}
FORBIDDEN_KEYS = {
    "answer", "answers", "decoded_text", "feature_values", "hidden_states",
    "input_ids", "instruction", "instructions", "label", "labels", "logit",
    "logits", "prediction", "predictions", "probabilities", "prompt",
    "prompts", "records", "row_ids", "task_id", "task_ids", "token_ids",
    "tool_payload", "user_message",
}


class ToolFailBenchRiskAwareHoldoutContractError(RuntimeError):
    """The holdout population, policy, reference, or contract differs."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = {key: child for key, child in value.items() if key != "semantic_sha256"}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pretty_json_bytes(value: Mapping[str, Any]) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def _assert_no_symlink(path: Path, *, allow_missing: bool) -> None:
    try:
        relative = path.absolute().relative_to(PROJECT_ROOT.absolute())
    except ValueError as error:
        raise ToolFailBenchRiskAwareHoldoutContractError(
            "path escapes project root"
        ) from error
    cursor = PROJECT_ROOT.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise ToolFailBenchRiskAwareHoldoutContractError(
                    "path contains symlink"
                )
        elif not allow_missing:
            raise ToolFailBenchRiskAwareHoldoutContractError(
                "required path is absent"
            )


def _load_json(path: Path, label: str) -> dict[str, Any]:
    _assert_no_symlink(path, allow_missing=False)
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise ToolFailBenchRiskAwareHoldoutContractError(
            f"cannot read {label}: {error}"
        ) from error
    if type(value) is not dict:
        raise ToolFailBenchRiskAwareHoldoutContractError(
            f"{label} must be an object"
        )
    return value


def _file_reference(relative: str) -> dict[str, Any]:
    path = PROJECT_ROOT / relative
    _assert_no_symlink(path, allow_missing=False)
    if not path.is_file():
        raise ToolFailBenchRiskAwareHoldoutContractError(
            f"reference is absent: {relative}"
        )
    return {
        "file_sha256": sha256_file(path),
        "relative_path": relative,
        "size_bytes": path.stat().st_size,
    }


def _scan_raw_free(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ToolFailBenchRiskAwareHoldoutContractError(
                f"non-finite value at {path}"
            )
        return
    if type(value) is list:
        for index, child in enumerate(value):
            _scan_raw_free(child, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is not str or key in FORBIDDEN_KEYS:
                raise ToolFailBenchRiskAwareHoldoutContractError(
                    f"raw or invalid key at {path}"
                )
            _scan_raw_free(child, f"{path}.{key}")
        return
    raise ToolFailBenchRiskAwareHoldoutContractError(
        f"unsupported value at {path}"
    )


def _verify_references() -> dict[str, dict[str, Any]]:
    observed: dict[str, dict[str, Any]] = {}
    for relative, (expected_file, expected_semantic) in REFERENCE_FILES.items():
        reference = _file_reference(relative)
        if reference["file_sha256"] != expected_file:
            raise ToolFailBenchRiskAwareHoldoutContractError(
                f"reference hash differs: {relative}"
            )
        if expected_semantic is not None:
            value = _load_json(PROJECT_ROOT / relative, relative)
            if (
                value.get("semantic_sha256") != expected_semantic
                or semantic_sha256(value) != expected_semantic
            ):
                raise ToolFailBenchRiskAwareHoldoutContractError(
                    f"reference semantic differs: {relative}"
                )
            reference["semantic_sha256"] = expected_semantic
        observed[relative] = reference
    return observed


def derive_holdout() -> dict[str, Any]:
    index_path = PROJECT_ROOT / SOURCE_INDEX_RELATIVE_PATH
    index = _load_json(index_path, "ToolFailBench index")
    if sha256_file(index_path) != REFERENCE_FILES[SOURCE_INDEX_RELATIVE_PATH][0]:
        raise ToolFailBenchRiskAwareHoldoutContractError("source index bytes differ")
    records = index.get("records")
    if type(records) is not list or len(records) != 1000:
        raise ToolFailBenchRiskAwareHoldoutContractError("source population differs")
    pilot_ids = set(pilot_contract._selected_ids_for_scan())
    excluded = set(source_contract.PRIOR_EXPOSED_TASK_IDS)
    holdout = [
        record
        for record in records
        if record.get("task_id") not in pilot_ids
        and record.get("task_id") not in excluded
    ]
    if (
        len(pilot_ids) != 40
        or len(excluded) != 1
        or len(holdout) != EXPECTED_HOLDOUT_ROWS
    ):
        raise ToolFailBenchRiskAwareHoldoutContractError(
            "holdout partition differs"
        )
    ids_sha = hashlib.sha256(
        canonical_json_bytes([item["task_id"] for item in holdout])
    ).hexdigest()
    records_sha = hashlib.sha256(canonical_json_bytes(holdout)).hexdigest()
    domains = dict(sorted(Counter(item["domain"] for item in holdout).items()))
    modes = dict(
        sorted(Counter(item["target_failure_mode"] for item in holdout).items())
    )
    cells = dict(
        sorted(
            Counter(
                f"{item['domain']}|{item['target_failure_mode']}"
                for item in holdout
            ).items()
        )
    )
    if (
        ids_sha != HOLDOUT_IDS_SHA256
        or records_sha != HOLDOUT_RECORDS_SHA256
        or domains != EXPECTED_DOMAIN_COUNTS
        or modes != EXPECTED_MODE_COUNTS
        or cells != EXPECTED_CELL_COUNTS
    ):
        raise ToolFailBenchRiskAwareHoldoutContractError(
            "holdout digest or counts differ"
        )
    return {
        "cell_counts": cells,
        "domain_counts": domains,
        "excluded_prior_exposed_rows": 1,
        "excluded_routing_pilot_rows": 40,
        "holdout_ids_sha256": ids_sha,
        "holdout_records_sha256": records_sha,
        "holdout_rows": EXPECTED_HOLDOUT_ROWS,
        "mode_counts": modes,
        "partition_rule": (
            "source_order_after_excluding_prior_exposed_and_40_preregistered_pilot_ids"
        ),
        "task_ids_persisted": False,
    }


def _implementation_references() -> dict[str, dict[str, Any]]:
    return {
        relative: _file_reference(relative)
        for relative in AUTHORING_IMPLEMENTATION_RELATIVE_PATHS
    }


def _assert_future_state_absent(
    *, require_runner_absent: bool, require_outputs_absent: bool
) -> None:
    if require_runner_absent:
        for relative in PLANNED_RUNNER_RELATIVE_PATHS:
            path = PROJECT_ROOT / relative
            _assert_no_symlink(path, allow_missing=True)
            if path.exists() or path.is_symlink():
                raise ToolFailBenchRiskAwareHoldoutContractError(
                    "future runner already exists"
                )
    if require_outputs_absent:
        for relative in (
            MATERIALIZATION_ROOT_RELATIVE_PATH,
            MATERIALIZATION_EVIDENCE_RELATIVE_PATH,
            EVALUATION_CANDIDATE_RELATIVE_PATH,
            EVALUATION_FINAL_RELATIVE_PATH,
            EVALUATION_EVIDENCE_RELATIVE_PATH,
        ):
            path = PROJECT_ROOT / relative
            _assert_no_symlink(path, allow_missing=True)
            if path.exists() or path.is_symlink():
                raise ToolFailBenchRiskAwareHoldoutContractError(
                    "future output already exists"
                )


def build_contract(
    *, require_runner_absent: bool = True, require_outputs_absent: bool = True
) -> dict[str, Any]:
    _assert_future_state_absent(
        require_runner_absent=require_runner_absent,
        require_outputs_absent=require_outputs_absent,
    )
    references = _verify_references()
    holdout = derive_holdout()
    pilot = _load_json(
        PROJECT_ROOT / PILOT_EVIDENCE_RELATIVE_PATH, "pilot evidence"
    )
    original = _load_json(
        PROJECT_ROOT / PILOT_CONTRACT_RELATIVE_PATH, "pilot contract"
    )
    implementation = _implementation_references()
    shard_rows = [
        {
            "row_count": EXPECTED_CELL_COUNTS[f"{domain}|{mode}"],
            "shard": f"{domain}__{mode}",
        }
        for domain in DOMAINS
        for mode in FAILURE_MODES
    ]
    value: dict[str, Any] = {
        "boundaries": {
            "full_holdout_model_outputs_observed_before_contract": False,
            "official_when2tool_test_reaccess_allowed": False,
            "pilot_result_observed_before_policy": True,
            "probe_fit_partial_fit_or_refit_allowed": False,
            "result_ignore_or_output_fabrication_final_answer_detection": False,
            "router_or_threshold_selection_on_holdout_allowed": False,
            "tool_execution_allowed": False,
        },
        "contract_version": 1,
        "holdout": holdout,
        "implementation": {
            "authoring_files": implementation,
            "authoring_files_sha256": hashlib.sha256(
                canonical_json_bytes(implementation)
            ).hexdigest(),
            "planned_runner_files": list(PLANNED_RUNNER_RELATIVE_PATHS),
        },
        "inputs": references,
        "materialization": {
            "default_and_prompt_generation": "exact_inherited_phase8_v1",
            "feature_extraction": (
                "exact_inherited_phase8_v1_last_input_token_29x2048_float32"
            ),
            "manifest": MATERIALIZATION_EVIDENCE_RELATIVE_PATH,
            "root": MATERIALIZATION_ROOT_RELATIVE_PATH,
            "shard_count": 20,
            "shards": shard_rows,
            "stage_commit_required_before_evaluation": True,
        },
        "metrics": {
            "assigned_denominator_includes_null_as_incorrect": True,
            "descriptive_router_metrics": [
                "overall_route_accuracy",
                "balanced_route_accuracy",
                "tool_required_recall",
                "control_direct_rate",
                "valid",
                "null",
            ],
            "failure_mode_and_domain_subgroups": True,
            "risk_cost": "(4*false_negative + 1*false_positive)/assigned",
            "same_row_correctness": True,
            "uncertainty_band_counts": True,
            "winner_selection": False,
        },
        "outputs": {
            "evaluation_candidate": EVALUATION_CANDIDATE_RELATIVE_PATH,
            "evaluation_evidence": EVALUATION_EVIDENCE_RELATIVE_PATH,
            "evaluation_final": EVALUATION_FINAL_RELATIVE_PATH,
            "materialization_evidence": MATERIALIZATION_EVIDENCE_RELATIVE_PATH,
            "materialization_root": MATERIALIZATION_ROOT_RELATIVE_PATH,
        },
        "predecessor": {
            "commit": PREDECESSOR_COMMIT,
            "tree": PREDECESSOR_TREE,
        },
        "prior_observations": {
            "design_informed_by_40_row_pilot": True,
            "pilot_evidence_file_sha256": REFERENCE_FILES[
                PILOT_EVIDENCE_RELATIVE_PATH
            ][0],
            "pilot_overall_metrics": pilot["metrics"]["overall"],
            "pilot_was_descriptive_and_not_used_for_threshold_search": True,
            "remaining_959_route_predictions_or_metrics_observed": False,
        },
        "risk_policy": {
            "false_negative_cost": 4,
            "false_positive_cost": 1,
            "high_threshold_inclusive": 0.8,
            "low_threshold_inclusive": 0.2,
            "probability_at_or_above_high": "tool",
            "probability_at_or_below_low": "direct",
            "prompt_null_in_uncertainty_band": "tool_fail_safe",
            "secondary_check_in_open_interval": "fixed_prompt_router",
            "threshold_derivation": (
                "cost_boundary_1/(4+1)=0.2_and_symmetric_complement_0.8"
            ),
            "threshold_or_rule_search_after_holdout_outputs": False,
        },
        "routers": {
            "comparators": [
                "default_agent",
                "fixed_prompt_router",
                "frozen_probe_threshold_0.5",
            ],
            "extension": (
                "frozen_probe_dual_threshold_with_prompt_secondary_check"
            ),
            "inherited_router_policy_sha256": hashlib.sha256(
                canonical_json_bytes(original["routers"])
            ).hexdigest(),
            "probe_c": 0.0001,
            "probe_candidate_index": 4,
            "probe_threshold": 0.5,
        },
        "runtime_policy": original["runtime_policy"],
        "scope": SCOPE,
        "stage_order": [
            "contract_commit",
            "runner_commit",
            "20_shard_materialization",
            "materialization_evidence_commit",
            "one_shot_no_fit_evaluation",
            "raw_free_result_commit",
            "deterministic_report",
        ],
        "status": "preregistered-before-959-row-model-output",
    }
    value["semantic_sha256"] = semantic_sha256(value)
    _scan_raw_free(value)
    return value


def validate_contract(value: Mapping[str, Any], *, expected: Mapping[str, Any]) -> None:
    if type(value) is not dict or set(value) != set(expected):
        raise ToolFailBenchRiskAwareHoldoutContractError(
            "contract schema differs"
        )
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise ToolFailBenchRiskAwareHoldoutContractError(
            "contract semantic differs"
        )
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise ToolFailBenchRiskAwareHoldoutContractError(
            "contract differs from fresh derivation"
        )
    _scan_raw_free(value)
    serialized = canonical_json_bytes(value)
    index = _load_json(
        PROJECT_ROOT / SOURCE_INDEX_RELATIVE_PATH, "ToolFailBench index"
    )
    pilot_ids = set(pilot_contract._selected_ids_for_scan())
    exposed = set(source_contract.PRIOR_EXPOSED_TASK_IDS)
    holdout_ids = {
        record["task_id"]
        for record in index["records"]
        if record["task_id"] not in pilot_ids and record["task_id"] not in exposed
    }
    if any(task_id.encode("utf-8") in serialized for task_id in holdout_ids):
        raise ToolFailBenchRiskAwareHoldoutContractError(
            "contract persisted holdout task IDs"
        )


def _write_no_clobber(path: Path, payload: bytes) -> None:
    if path != PROJECT_ROOT / CONTRACT_RELATIVE_PATH:
        raise ToolFailBenchRiskAwareHoldoutContractError(
            "contract path differs"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink(path.parent, allow_missing=False)
    if path.exists() or path.is_symlink():
        if path.is_file() and not path.is_symlink() and path.read_bytes() == payload:
            return
        raise ToolFailBenchRiskAwareHoldoutContractError(
            "distinct contract exists"
        )
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".candidate",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path, follow_symlinks=False)
        except FileExistsError as error:
            raise ToolFailBenchRiskAwareHoldoutContractError(
                "contract publish lost race"
            ) from error
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def author_contract() -> dict[str, Any]:
    value = build_contract(require_runner_absent=True, require_outputs_absent=True)
    _write_no_clobber(
        PROJECT_ROOT / CONTRACT_RELATIVE_PATH, pretty_json_bytes(value)
    )
    return verify_contract_file()


def verify_contract_file() -> dict[str, Any]:
    path = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    value = _load_json(path, "risk-aware holdout contract")
    expected = build_contract(
        require_runner_absent=False, require_outputs_absent=False
    )
    validate_contract(value, expected=expected)
    return {
        "contract_file_sha256": sha256_file(path),
        "contract_semantic_sha256": value["semantic_sha256"],
        "contract_size_bytes": path.stat().st_size,
        "holdout_rows": value["holdout"]["holdout_rows"],
    }
