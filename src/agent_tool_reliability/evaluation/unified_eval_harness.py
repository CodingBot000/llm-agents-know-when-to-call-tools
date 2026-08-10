"""Normalize committed experiment evidence into a read-only evaluation catalog."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CATALOG_RELATIVE_PATH = "experiments/evaluation/catalog.v1.json"
MARKDOWN_RELATIVE_PATH = "experiments/evaluation/catalog.v1.md"
SOURCE_SPECS = (
    {
        "experiment_id": "linear_probe_model_selection_validation",
        "path": "experiments/manifests/phase1h_qwen3_1_7b_linear_probe.v2.json",
        "file_sha256": "0a39dab65f85bd1e98431a673a4c4ba1b2a9090e5ba22d92a11493e83deec1b7",
        "semantic_sha256": "01895289a1f1d643c28b972213e8291cd1a9d096c5064a4dadf143e9212cf504",
        "scope": "phase1h-qwen3-linear-probe-evidence-v2",
        "status": "verified_complete",
    },
    {
        "experiment_id": "linear_probe_official_test",
        "path": "experiments/manifests/phase1h_qwen3_1_7b_official_test_evaluation.v2.json",
        "file_sha256": "b8f7e5efef1a3c2f57c718f1bdbe17f4f1e26a35b30aa85e040617dc3a529b2f",
        "semantic_sha256": "89ec6bb1ef0975604a2f6f357aa8a6cbcbc60d4c3817bffa53fe3f21d7482255",
        "scope": "phase1h-official-test-evaluation-evidence-v2",
        "status": "complete",
    },
    {
        "experiment_id": "three_router_common_validation",
        "path": "experiments/manifests/phase2_qwen3_1_7b_three_router_validation_comparison.v1.json",
        "file_sha256": "6b3faa4c0baa949ee7b2678b29140990c5a206378187acb446514391bd29a82a",
        "semantic_sha256": "a2462e4ee2945bd1ca812d9633789b173fdcbf314601d547d11e5079a63bce8f",
        "scope": "phase2-three-router-validation-comparison-evidence-v1",
        "status": "complete",
    },
    {
        "experiment_id": "counting_action_success_pilot",
        "path": "experiments/manifests/phase2_qwen3_1_7b_counting_routing_pilot.v1.json",
        "file_sha256": "c5173bda6b7548a7e40dffffff74ccc4d7b30b605a5843f90975d5f45eb4f072",
        "semantic_sha256": "424e47104d7c44fb20f89ab020dcfbc7d0ab32f08c748c4e7a52073dba828cdb",
        "scope": "phase2-qwen3-counting-routing-success-pilot-evidence-v1",
        "status": "complete",
    },
    {
        "experiment_id": "counting_threshold_sweep",
        "path": "experiments/threshold/counting_env_threshold_sweep.v2.json",
        "file_sha256": "c362de86db1413124c4c1bc5f682ccdc8964dbebd80c9d46a8d925d534ed28ca",
        "semantic_sha256": "45faab2ee9bd08a70763a8697e1b9a9e0fc0d8603a3de86822a201be052a0490",
        "scope": "phase5-qwen3-counting-threshold-sweep-result-v2",
        "status": "complete",
    },
    {
        "experiment_id": "counting_langgraph_replay",
        "path": "experiments/workflows/counting_env_langgraph_replay.v1.json",
        "file_sha256": "f45e3d771f9b4038ed8359e5cfe069be7f21c6a0b94478ee9503454ac963a4b1",
        "semantic_sha256": "a43703098c1a3a761e7b45fc75ba74385a385713d2173087df1c3e6f182e3a9f",
        "scope": "phase6-qwen3-counting-langgraph-replay-evidence-v1",
        "status": "completed",
    },
    {
        "experiment_id": "multistep_probe_transfer",
        "path": "experiments/multistep/qwen3_1_7b_multistep_probe_transfer.v1.json",
        "file_sha256": "040355a08b9a337bc54972d63a31161df1937ac8df3652e28aeea5e39cb641a1",
        "semantic_sha256": "c7ef8d23ca831bdf908d799fe9f31208618d9feb590d697ef788d76e2e9e880b",
        "scope": "phase7-multistep-probe-transfer-evidence-v1",
        "status": "complete",
    },
    {
        "experiment_id": "toolfailbench_routing_pilot",
        "path": "experiments/manifests/phase8_qwen3_1_7b_toolfailbench_routing_pilot.v2.json",
        "file_sha256": "bbf1610c5f0ace9e81860801d5d4adda4be505b013cc942584c0677d1c7634d9",
        "semantic_sha256": "073d9059b04f1a96bea0fdc2347b424d157104e5260edfbee0d55de93d5caaac",
        "scope": "phase8-toolfailbench-routing-pilot-evaluation-v2-evidence",
        "status": "complete",
    },
    {
        "experiment_id": "toolfailbench_risk_aware_holdout",
        "path": "experiments/manifests/phase9_qwen3_1_7b_toolfailbench_risk_aware_holdout.v1.json",
        "file_sha256": "09eabe15b91bd7d5e67ee28c19a71d785f1044d189925ef701974e254e406c47",
        "semantic_sha256": "d5145fd2b1114d1f99d6cbec339392497ff756dbe2a4a110dd8817bc2140769f",
        "scope": "phase9-toolfailbench-risk-aware-holdout-v1-evaluation-evidence",
        "status": "complete",
    },
)
FORBIDDEN_KEYS = {
    "answer",
    "answers",
    "feature_values",
    "hidden_states",
    "instruction",
    "instructions",
    "label",
    "labels",
    "logit",
    "logits",
    "prediction",
    "predictions",
    "probabilities",
    "prompt",
    "prompts",
    "records",
    "row_ids",
    "task_id",
    "task_ids",
    "tool_payload",
}


class UnifiedEvalHarnessError(RuntimeError):
    """A fixed evidence source or generated catalog differs."""


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = {key: child for key, child in value.items() if key != "semantic_sha256"}
    return hashlib.sha256(_canonical_json_bytes(payload)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_path(path: Path, root: Path, *, must_exist: bool) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise UnifiedEvalHarnessError("evaluation path escapes project root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise UnifiedEvalHarnessError("evaluation path contains symlink")
    if must_exist and not path.is_file():
        raise UnifiedEvalHarnessError("required evaluation file is absent")


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise UnifiedEvalHarnessError(f"cannot read evaluation JSON: {error}") from error
    if type(value) is not dict:
        raise UnifiedEvalHarnessError("evaluation JSON must be an object")
    return value


def _q12(value: float) -> str:
    if type(value) is not float:
        raise UnifiedEvalHarnessError("catalog metric must originate from float")
    return format(
        Decimal(str(value)).quantize(
            Decimal("0.000000000001"), rounding=ROUND_HALF_EVEN
        ),
        "f",
    )


def _scan_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, child in value.items():
            if key in FORBIDDEN_KEYS:
                raise UnifiedEvalHarnessError(f"raw field at {path}.{key}")
            _scan_raw_free(child, f"{path}.{key}")
    elif type(value) is list:
        for index, child in enumerate(value):
            _scan_raw_free(child, f"{path}[{index}]")


def load_sources(root: Path = PROJECT_ROOT) -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    for spec in SOURCE_SPECS:
        path = root / spec["path"]
        _assert_path(path, root, must_exist=True)
        if _sha256_file(path) != spec["file_sha256"]:
            raise UnifiedEvalHarnessError(
                f"source file hash differs: {spec['experiment_id']}"
            )
        value = _load_json(path)
        if (
            value.get("scope") != spec["scope"]
            or value.get("status") != spec["status"]
            or value.get("semantic_sha256") != spec["semantic_sha256"]
            or value.get("semantic_sha256") != _semantic_sha256(value)
        ):
            raise UnifiedEvalHarnessError(
                f"source envelope differs: {spec['experiment_id']}"
            )
        loaded[spec["experiment_id"]] = value
    return loaded


def _metric(
    *,
    context: Mapping[str, str] | None,
    metric: str,
    population: int,
    role: str,
    system: str,
    unit: str,
    value: str,
) -> dict[str, Any]:
    if (
        type(population) is not int
        or population <= 0
        or type(value) is not str
        or not value
    ):
        raise UnifiedEvalHarnessError("normalized metric differs")
    normalized_context = dict(context or {})
    if any(type(key) is not str or type(item) is not str for key, item in normalized_context.items()):
        raise UnifiedEvalHarnessError("normalized metric context differs")
    return {
        "context": normalized_context,
        "metric": metric,
        "population": population,
        "role": role,
        "system": system,
        "unit": unit,
        "value": value,
    }


def _entry(
    *,
    claim_boundary: str,
    dataset: str,
    experiment_id: str,
    independent_evaluation: bool,
    metrics: Sequence[dict[str, Any]],
    phase: str,
    scientific_role: str,
) -> dict[str, Any]:
    spec = next(item for item in SOURCE_SPECS if item["experiment_id"] == experiment_id)
    return {
        "claim_boundary": claim_boundary,
        "dataset": dataset,
        "experiment_id": experiment_id,
        "independent_evaluation": independent_evaluation,
        "metrics": list(metrics),
        "phase": phase,
        "scientific_role": scientific_role,
        "source": {
            "file_sha256": spec["file_sha256"],
            "relative_path": spec["path"],
            "semantic_sha256": spec["semantic_sha256"],
        },
    }


def _adapt_probe_validation(value: Mapping[str, Any]) -> dict[str, Any]:
    selected = value["selection"]
    candidates = value["candidate_metrics_q12"]
    if (
        selected != {"selected_c": 0.0001, "selected_candidate_index": 4}
        or type(candidates) is not list
        or len(candidates) != 6
        or candidates[4]["candidate_index"] != 4
        or candidates[4]["c"] != 0.0001
        or value["dataset"]["validation"]["binary_valid_count"] != 167
    ):
        raise UnifiedEvalHarnessError("probe validation adapter differs")
    selected_metric = candidates[4]
    metrics = [
        _metric(
            context={"split": "model_selection_validation"},
            metric="auroc",
            population=167,
            role="selection_primary",
            system="frozen_probe_candidate_4",
            unit="rate",
            value=selected_metric["validation_auroc_q12"],
        ),
        _metric(
            context={"split": "model_selection_validation"},
            metric="log_loss",
            population=167,
            role="selection_tiebreak",
            system="frozen_probe_candidate_4",
            unit="loss",
            value=selected_metric["validation_log_loss_q12"],
        ),
    ]
    return _entry(
        claim_boundary="used_for_candidate_selection_not_unbiased",
        dataset="When2Tool single-hop validation",
        experiment_id="linear_probe_model_selection_validation",
        independent_evaluation=False,
        metrics=metrics,
        phase="Phase 1-H",
        scientific_role="model_selection_validation",
    )


def _adapt_official_test(value: Mapping[str, Any]) -> dict[str, Any]:
    overall = value["metrics"]["overall"]
    if (
        overall["assigned_count"] != 2250
        or overall["binary_valid_count"] != 1959
        or sum(overall["confusion_tn_fp_fn_tp"]) != 1959
        or value["boundaries"]["official_metric_attempt_number"] != 1
    ):
        raise UnifiedEvalHarnessError("official-test adapter differs")
    metrics = [
        _metric(context={"split": "official_test"}, metric="auroc", population=1959,
                role="primary", system="frozen_probe_candidate_4", unit="rate",
                value=overall["q12"]["auroc"]),
        _metric(context={"split": "official_test"}, metric="log_loss", population=1959,
                role="secondary", system="frozen_probe_candidate_4", unit="loss",
                value=overall["q12"]["log_loss"]),
        _metric(context={"split": "official_test"}, metric="accuracy", population=1959,
                role="descriptive", system="frozen_probe_candidate_4", unit="rate",
                value=_q12(overall["accuracy"])),
        _metric(context={"split": "official_test"}, metric="binary_coverage", population=2250,
                role="descriptive", system="frozen_probe_candidate_4", unit="rate",
                value=_q12(overall["binary_coverage"])),
    ]
    return _entry(
        claim_boundary="independent_local_protocol_not_official_code_reproduction",
        dataset="When2Tool official test",
        experiment_id="linear_probe_official_test",
        independent_evaluation=True,
        metrics=metrics,
        phase="Phase 1-H",
        scientific_role="one_shot_independent_test",
    )


def _adapt_three_router(value: Mapping[str, Any]) -> dict[str, Any]:
    common = value["metrics"]["common_primary"]
    if common["common_count"] != 103 or set(common["routers"]) != {"native", "probe", "prompt"}:
        raise UnifiedEvalHarnessError("three-router adapter differs")
    metrics: list[dict[str, Any]] = []
    for system in ("probe", "prompt", "native"):
        item = common["routers"][system]
        if item["count"] != 103:
            raise UnifiedEvalHarnessError("three-router population differs")
        metrics.append(_metric(
            context={"population": "all_three_binary_common"},
            metric="balanced_accuracy",
            population=103,
            role="paired_descriptive",
            system=system,
            unit="rate",
            value=_q12(item["balanced_accuracy"]),
        ))
    return _entry(
        claim_boundary="validation_rows_and_availability_common_denominator",
        dataset="When2Tool validation common rows",
        experiment_id="three_router_common_validation",
        independent_evaluation=False,
        metrics=metrics,
        phase="Phase 2",
        scientific_role="paired_validation_comparison",
    )


def _adapt_counting(value: Mapping[str, Any]) -> dict[str, Any]:
    metrics_source = value["metrics"]
    if metrics_source["assigned_count"] != 55 or set(metrics_source["routers"]) != {"native", "probe", "prompt"}:
        raise UnifiedEvalHarnessError("counting adapter differs")
    metrics: list[dict[str, Any]] = []
    for system in ("native", "probe", "prompt"):
        item = metrics_source["routers"][system]
        metrics.extend([
            _metric(context={}, metric="assigned_task_success", population=55,
                    role="descriptive", system=system, unit="rate",
                    value=_q12(item["assigned_success_rate"])),
            _metric(context={}, metric="tool_route_count", population=55,
                    role="descriptive", system=system, unit="count",
                    value=str(item["tool_route_count"])),
        ])
    return _entry(
        claim_boundary="bounded_counting_action_set_not_general_task_success",
        dataset="When2Tool CountingEnv validation",
        experiment_id="counting_action_success_pilot",
        independent_evaluation=False,
        metrics=metrics,
        phase="Phase 2",
        scientific_role="bounded_validation_pilot",
    )


def _adapt_threshold(value: Mapping[str, Any]) -> dict[str, Any]:
    source = value["metrics"]
    if source["threshold_count"] != 11 or len(source["points"]) != 11:
        raise UnifiedEvalHarnessError("threshold adapter differs")
    metrics: list[dict[str, Any]] = []
    for index, point in enumerate(source["points"]):
        expected_threshold = f"{index / 10:.1f}"
        if point["threshold"] != expected_threshold or point["assigned_count"] != 55:
            raise UnifiedEvalHarnessError("threshold point differs")
        context = {"threshold": expected_threshold}
        metrics.extend([
            _metric(context=context, metric="assigned_task_success", population=55,
                    role="grid_point_no_winner", system="frozen_probe", unit="rate",
                    value=_q12(point["assigned_task_success_rate"])),
            _metric(context=context, metric="tool_call_count", population=55,
                    role="grid_point_no_winner", system="frozen_probe", unit="count",
                    value=str(point["tool_call_count"])),
        ])
    return _entry(
        claim_boundary="all_grid_points_reported_no_threshold_winner",
        dataset="When2Tool CountingEnv validation",
        experiment_id="counting_threshold_sweep",
        independent_evaluation=False,
        metrics=metrics,
        phase="Phase 5",
        scientific_role="descriptive_validation_sweep",
    )


def _adapt_workflow(value: Mapping[str, Any]) -> dict[str, Any]:
    source = value["metrics"]
    if source["assigned_count"] != 55 or source["success_count"] + source["failure_count"] != 55:
        raise UnifiedEvalHarnessError("workflow adapter differs")
    metrics = [
        _metric(context={}, metric="assigned_task_success", population=55,
                role="replayed_descriptive", system="frozen_probe_langgraph", unit="rate",
                value=_q12(source["success_count"] / 55.0)),
        _metric(context={}, metric="tool_route_count", population=55,
                role="replayed_descriptive", system="frozen_probe_langgraph", unit="count",
                value=str(source["route_counts"]["tool"])),
    ]
    return _entry(
        claim_boundary="orchestration_replay_not_new_performance_estimate",
        dataset="When2Tool CountingEnv validation",
        experiment_id="counting_langgraph_replay",
        independent_evaluation=False,
        metrics=metrics,
        phase="Phase 6",
        scientific_role="deterministic_orchestration_replay",
    )


def _adapt_multistep(value: Mapping[str, Any]) -> dict[str, Any]:
    source = value["metrics"]
    if (
        value["state_count"] != 1350
        or source["step_recall"] != {"count": 380, "q12": "0.281481481481", "total": 1350}
        or source["chain_success"] != {"count": 12, "q12": "0.026666666667", "total": 450}
    ):
        raise UnifiedEvalHarnessError("multistep adapter differs")
    metrics = [
        _metric(context={"state": "teacher_forced"}, metric="step_recall", population=1350,
                role="primary", system="frozen_probe", unit="rate",
                value=source["step_recall"]["q12"]),
        _metric(context={"chain": "first_false_negative_terminates"}, metric="chain_success",
                population=450, role="primary", system="frozen_probe", unit="rate",
                value=source["chain_success"]["q12"]),
    ]
    return _entry(
        claim_boundary="teacher_forced_routing_chain_not_end_to_end_tool_success",
        dataset="When2Tool multi-hop test",
        experiment_id="multistep_probe_transfer",
        independent_evaluation=True,
        metrics=metrics,
        phase="Phase 7",
        scientific_role="external_transfer_evaluation",
    )


def _adapt_phase8(value: Mapping[str, Any]) -> dict[str, Any]:
    overall = value["metrics"]["overall"]
    if value["population"]["pilot_rows"] != 40 or set(overall) != {"default_agent", "probe_router", "prompt_router"}:
        raise UnifiedEvalHarnessError("Phase 8 adapter differs")
    metrics = [
        _metric(context={"population": "deterministic_pilot"}, metric="route_accuracy",
                population=40, role="descriptive_no_winner", system=system, unit="rate",
                value=overall[system]["overall_route_accuracy_q12"])
        for system in ("default_agent", "probe_router", "prompt_router")
    ]
    return _entry(
        claim_boundary="routing_only_pilot_not_full_population_or_final_answer_quality",
        dataset="ToolFailBench deterministic pilot",
        experiment_id="toolfailbench_routing_pilot",
        independent_evaluation=False,
        metrics=metrics,
        phase="Phase 8",
        scientific_role="descriptive_external_pilot",
    )


def _adapt_phase9(value: Mapping[str, Any]) -> dict[str, Any]:
    overall = value["metrics"]["overall"]
    systems = ("default_agent", "prompt_router", "probe_router", "risk_aware_router")
    if value["row_count"] != 959 or set(overall) != set(systems):
        raise UnifiedEvalHarnessError("Phase 9 adapter differs")
    metrics: list[dict[str, Any]] = []
    for system in systems:
        metrics.extend([
            _metric(context={"cost": "FN4_FP1"}, metric="route_accuracy", population=959,
                    role="primary", system=system, unit="rate",
                    value=overall[system]["overall_route_accuracy_q12"]),
            _metric(context={"cost": "FN4_FP1"}, metric="risk_cost_per_assigned",
                    population=959, role="primary", system=system,
                    unit="cost_per_assigned",
                    value=overall[system]["risk_cost_per_assigned_q12"]),
        ])
    return _entry(
        claim_boundary="fixed_extension_negative_result_no_posthoc_policy_change",
        dataset="ToolFailBench unseen holdout",
        experiment_id="toolfailbench_risk_aware_holdout",
        independent_evaluation=True,
        metrics=metrics,
        phase="Phase 9",
        scientific_role="one_shot_external_holdout",
    )


def build_catalog(sources: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    adapters = (
        _adapt_probe_validation,
        _adapt_official_test,
        _adapt_three_router,
        _adapt_counting,
        _adapt_threshold,
        _adapt_workflow,
        _adapt_multistep,
        _adapt_phase8,
        _adapt_phase9,
    )
    entries = [
        adapter(sources[spec["experiment_id"]])
        for spec, adapter in zip(SOURCE_SPECS, adapters, strict=True)
    ]
    source_inventory = [
        {
            "experiment_id": spec["experiment_id"],
            "file_sha256": spec["file_sha256"],
            "relative_path": spec["path"],
            "semantic_sha256": spec["semantic_sha256"],
        }
        for spec in SOURCE_SPECS
    ]
    catalog: dict[str, Any] = {
        "boundaries": {
            "cross_population_ranking_performed": False,
            "metric_recomputation_performed": False,
            "model_generation_prediction_fit_or_tool_execution_performed": False,
            "policy_prompt_threshold_or_winner_selected": False,
            "source_evidence_read_only": True,
        },
        "catalog_version": 1,
        "experiments": entries,
        "scope": "agent-tool-reliability-unified-evaluation-catalog-v1",
        "source_count": len(SOURCE_SPECS),
        "source_inventory": source_inventory,
        "sources_sha256": hashlib.sha256(_canonical_json_bytes(source_inventory)).hexdigest(),
        "status": "complete",
    }
    catalog["semantic_sha256"] = _semantic_sha256(catalog)
    _scan_raw_free(catalog)
    return catalog


def render_markdown(catalog: Mapping[str, Any]) -> bytes:
    lines = [
        "# Unified Evaluation Catalog",
        "",
        "이 catalog는 서로 다른 population과 scientific role을 가진 committed result를 같은 schema로 표시한다.",
        "Metric을 다시 계산하거나 서로 다른 분모의 숫자로 winner를 고르지 않는다.",
        "",
        "```mermaid",
        "flowchart LR",
        '    A["9 committed raw-free results"] --> B["Exact hash + semantic verification"]',
        '    B --> C["Source-specific adapters"]',
        '    C --> D["Uniform metric records"]',
        '    D --> E["JSON catalog + Markdown report"]',
        "```",
        "",
        "## Experiment inventory",
        "",
        "| Phase | Experiment | Dataset | Scientific role | Independent | Claim boundary |",
        "|---|---|---|---|---:|---|",
    ]
    for entry in catalog["experiments"]:
        lines.append(
            f"| {entry['phase']} | `{entry['experiment_id']}` | {entry['dataset']} | "
            f"`{entry['scientific_role']}` | "
            f"{'yes' if entry['independent_evaluation'] else 'no'} | "
            f"`{entry['claim_boundary']}` |"
        )
    lines.extend([
        "",
        "## Normalized metrics",
        "",
        "`population`은 각 metric의 실제 denominator다. 같은 이름이라도 dataset·role·population이 다르면 직접 순위를",
        "매기지 않는다.",
        "",
        "| Experiment | System | Metric | Value | Unit | Population | Role | Context |",
        "|---|---|---|---:|---|---:|---|---|",
    ])
    for entry in catalog["experiments"]:
        for metric in entry["metrics"]:
            context = ", ".join(
                f"{key}={value}" for key, value in metric["context"].items()
            ) or "—"
            lines.append(
                f"| `{entry['experiment_id']}` | `{metric['system']}` | "
                f"`{metric['metric']}` | `{metric['value']}` | {metric['unit']} | "
                f"{metric['population']} | `{metric['role']}` | {context} |"
            )
    lines.extend([
        "",
        "## Reading rules",
        "",
        "1. Model-selection validation은 candidate 선택에 이미 쓰였으므로 independent test가 아니다.",
        "2. Official-test result는 이 local independent protocol 안에서만 one-shot이며 official code reproduction이 아니다.",
        "3. Counting success는 bounded action set이고 LangGraph 값은 같은 result의 orchestration replay다.",
        "4. Multi-step chain success는 teacher-forced routing이며 end-to-end tool success가 아니다.",
        "5. ToolFailBench Phase 8은 40행 descriptive pilot, Phase 9만 고정 extension의 959행 one-shot holdout이다.",
        "6. Threshold sweep는 11개 점을 모두 보이며 winner를 선택하지 않는다.",
        "",
        f"Source inventory SHA-256: `{catalog['sources_sha256']}`",
        f"Catalog semantic SHA-256: `{catalog['semantic_sha256']}`",
        "",
    ])
    return "\n".join(lines).encode("utf-8")


def _publish_no_clobber(path: Path, payload: bytes, root: Path) -> None:
    _assert_path(path, root, must_exist=False)
    if path.exists() or path.is_symlink():
        if path.is_file() and not path.is_symlink() and path.read_bytes() == payload:
            return
        raise UnifiedEvalHarnessError("refusing to overwrite evaluation output")
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_path(path.parent, root, must_exist=False)
    candidate = path.with_name(f".{path.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise UnifiedEvalHarnessError("orphan evaluation candidate exists")
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(candidate, path, follow_symlinks=False)
        except FileExistsError as error:
            raise UnifiedEvalHarnessError("evaluation publish lost race") from error
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        candidate.unlink(missing_ok=True)


def write_catalog(root: Path = PROJECT_ROOT) -> tuple[Path, Path]:
    catalog = build_catalog(load_sources(root))
    catalog_path = root / CATALOG_RELATIVE_PATH
    markdown_path = root / MARKDOWN_RELATIVE_PATH
    _publish_no_clobber(catalog_path, _canonical_json_bytes(catalog) + b"\n", root)
    _publish_no_clobber(markdown_path, render_markdown(catalog), root)
    return catalog_path, markdown_path


def verify_catalog(root: Path = PROJECT_ROOT) -> tuple[Path, Path]:
    expected = build_catalog(load_sources(root))
    catalog_path = root / CATALOG_RELATIVE_PATH
    markdown_path = root / MARKDOWN_RELATIVE_PATH
    _assert_path(catalog_path, root, must_exist=True)
    _assert_path(markdown_path, root, must_exist=True)
    actual = _load_json(catalog_path)
    if _canonical_json_bytes(actual) != _canonical_json_bytes(expected):
        raise UnifiedEvalHarnessError("evaluation catalog differs")
    if markdown_path.read_bytes() != render_markdown(expected):
        raise UnifiedEvalHarnessError("evaluation Markdown differs")
    return catalog_path, markdown_path
