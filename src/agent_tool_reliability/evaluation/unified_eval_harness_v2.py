"""Extend the immutable unified catalog v1 with committed BFCL evidence."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

from agent_tool_reliability.evaluation import (
    bfcl_failure_aware_confirmation_report as bfcl_report,
)
from agent_tool_reliability.evaluation import unified_eval_harness as v1


PROJECT_ROOT = v1.PROJECT_ROOT
CATALOG_RELATIVE_PATH = "experiments/evaluation/catalog.v2.json"
MARKDOWN_RELATIVE_PATH = "experiments/evaluation/catalog.v2.md"
PREDECESSOR_CATALOG_JSON_SHA256 = (
    "7c971d976e90851e7130dd1d854c55c980a2a9bcf2120b483a8446a42b5e9ca5"
)
PREDECESSOR_CATALOG_MARKDOWN_SHA256 = (
    "37e6c3606e5e795f6512ca57bf5ccbd22a3dfff4c6b5f448ea8883a6d156796f"
)
PREDECESSOR_CATALOG_SEMANTIC_SHA256 = (
    "0af2852941c6c397a383a750ac01f052c99ca444148ca9ba2db8bb9157eb2ed9"
)
BFCL_SOURCE_SPEC = {
    "experiment_id": "bfcl_failure_aware_confirmation",
    "path": (
        "experiments/manifests/"
        "phase11_qwen3_1_7b_bfcl_failure_aware_confirmation.v1.json"
    ),
    "file_sha256": (
        "5fca7f3d7dcc6b0a208293471d9d509bfce04db1bdcf91bcd5b3f681cbce197a"
    ),
    "semantic_sha256": (
        "b3634d95725953d0dbb1f58989c1cf6805fc27c12fb0973d3bfde3cbde3ef71d"
    ),
    "scope": "phase11-bfcl-failure-aware-confirmation-v1-evaluation-evidence",
    "status": "complete",
}
SOURCE_SPECS = (*v1.SOURCE_SPECS, BFCL_SOURCE_SPEC)
UnifiedEvalHarnessV2Error = v1.UnifiedEvalHarnessError


def _validate_predecessor_catalog(root: Path) -> None:
    json_path = root / v1.CATALOG_RELATIVE_PATH
    markdown_path = root / v1.MARKDOWN_RELATIVE_PATH
    v1._assert_path(json_path, root, must_exist=True)
    v1._assert_path(markdown_path, root, must_exist=True)
    if (
        v1._sha256_file(json_path) != PREDECESSOR_CATALOG_JSON_SHA256
        or v1._sha256_file(markdown_path)
        != PREDECESSOR_CATALOG_MARKDOWN_SHA256
    ):
        raise UnifiedEvalHarnessV2Error("predecessor catalog bytes differ")
    v1.verify_catalog(root)


def _load_bfcl_source(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    path = root / BFCL_SOURCE_SPEC["path"]
    v1._assert_path(path, root, must_exist=True)
    if v1._sha256_file(path) != BFCL_SOURCE_SPEC["file_sha256"]:
        raise UnifiedEvalHarnessV2Error("BFCL source file hash differs")
    value = v1._load_json(path)
    if (
        value.get("scope") != BFCL_SOURCE_SPEC["scope"]
        or value.get("status") != BFCL_SOURCE_SPEC["status"]
        or value.get("semantic_sha256") != BFCL_SOURCE_SPEC["semantic_sha256"]
        or value.get("semantic_sha256") != v1._semantic_sha256(value)
    ):
        raise UnifiedEvalHarnessV2Error("BFCL source envelope differs")
    try:
        bfcl_report._validate_evidence(value)
    except bfcl_report.BFCLFailureAwareConfirmationReportError as error:
        raise UnifiedEvalHarnessV2Error(f"BFCL source validation failed: {error}") from error
    return value


def load_sources(root: Path = PROJECT_ROOT) -> dict[str, dict[str, Any]]:
    _validate_predecessor_catalog(root)
    sources = v1.load_sources(root)
    sources[BFCL_SOURCE_SPEC["experiment_id"]] = _load_bfcl_source(root)
    if tuple(sources) != tuple(spec["experiment_id"] for spec in SOURCE_SPECS):
        raise UnifiedEvalHarnessV2Error("v2 source order differs")
    return sources


def _entry(
    *,
    claim_boundary: str,
    dataset: str,
    experiment_id: str,
    independent_evaluation: bool,
    metrics: list[dict[str, Any]],
    phase: str,
    scientific_role: str,
) -> dict[str, Any]:
    spec = next(item for item in SOURCE_SPECS if item["experiment_id"] == experiment_id)
    return {
        "claim_boundary": claim_boundary,
        "dataset": dataset,
        "experiment_id": experiment_id,
        "independent_evaluation": independent_evaluation,
        "metrics": metrics,
        "phase": phase,
        "scientific_role": scientific_role,
        "source": {
            "file_sha256": spec["file_sha256"],
            "relative_path": spec["path"],
            "semantic_sha256": spec["semantic_sha256"],
        },
    }


def _adapt_bfcl(value: Mapping[str, Any]) -> dict[str, Any]:
    try:
        bfcl_report._validate_evidence(value)
    except bfcl_report.BFCLFailureAwareConfirmationReportError as error:
        raise UnifiedEvalHarnessV2Error(f"BFCL adapter differs: {error}") from error
    overall = value["metrics"]["overall"]
    systems = ("probe_router", "prompt_router", "risk_aware_router")
    expected = {
        "probe_router": ("0.549060542797", "0.638830897704"),
        "prompt_router": ("0.847599164927", "0.327766179541"),
        "risk_aware_router": ("0.716075156576", "0.340292275574"),
    }
    if (
        value["row_count"] != 479
        or tuple(overall) != systems
        or value["boundaries"]["router_or_threshold_selection_performed"]
        is not False
        or value["boundaries"]["tool_execution_performed"] is not False
        or value["boundaries"]["bfcl_answer_correctness_evaluated"] is not False
    ):
        raise UnifiedEvalHarnessV2Error("BFCL adapter boundary differs")
    metrics: list[dict[str, Any]] = []
    for system in systems:
        item = overall[system]
        accuracy, risk_cost = expected[system]
        if (
            item["assigned"] != 479
            or item["direct_required_assigned"] != 239
            or item["tool_required_assigned"] != 240
            or item["overall_route_accuracy_q12"] != accuracy
            or item["risk_cost_per_assigned_q12"] != risk_cost
        ):
            raise UnifiedEvalHarnessV2Error("BFCL adapter metric differs")
        metrics.extend([
            v1._metric(
                context={"cost": "FN4_FP1", "evaluation": "routing_only"},
                metric="route_accuracy",
                population=479,
                role="fixed_policy_confirmation",
                system=system,
                unit="rate",
                value=accuracy,
            ),
            v1._metric(
                context={"cost": "FN4_FP1", "evaluation": "routing_only"},
                metric="risk_cost_per_assigned",
                population=479,
                role="fixed_policy_confirmation",
                system=system,
                unit="cost_per_assigned",
                value=risk_cost,
            ),
        ])
    return _entry(
        claim_boundary=(
            "routing_only_no_tool_or_answer_correctness_no_posthoc_selection"
        ),
        dataset="BFCL content-blind confirmation subset",
        experiment_id=BFCL_SOURCE_SPEC["experiment_id"],
        independent_evaluation=True,
        metrics=metrics,
        phase="Phase 11",
        scientific_role="one_shot_cross_benchmark_confirmation",
    )


def build_catalog(sources: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    expected_ids = tuple(spec["experiment_id"] for spec in SOURCE_SPECS)
    if type(sources) is not dict or tuple(sources) != expected_ids:
        raise UnifiedEvalHarnessV2Error("v2 source inventory differs")
    v1_sources = {
        spec["experiment_id"]: sources[spec["experiment_id"]]
        for spec in v1.SOURCE_SPECS
    }
    predecessor = v1.build_catalog(v1_sources)
    if (
        predecessor["catalog_version"] != 1
        or predecessor["source_count"] != 9
        or predecessor["semantic_sha256"]
        != PREDECESSOR_CATALOG_SEMANTIC_SHA256
    ):
        raise UnifiedEvalHarnessV2Error("predecessor catalog semantics differ")
    entries = [*predecessor["experiments"], _adapt_bfcl(sources[BFCL_SOURCE_SPEC["experiment_id"]])]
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
            "aggregate_metric_algebra_validated": True,
            "cross_population_ranking_performed": False,
            "model_generation_prediction_fit_or_tool_execution_performed": False,
            "new_performance_metric_computed": False,
            "policy_prompt_threshold_or_winner_selected": False,
            "source_evidence_read_only": True,
        },
        "catalog_version": 2,
        "experiments": entries,
        "predecessor_catalog": {
            "catalog_version": 1,
            "file_sha256": PREDECESSOR_CATALOG_JSON_SHA256,
            "markdown_file_sha256": PREDECESSOR_CATALOG_MARKDOWN_SHA256,
            "semantic_sha256": PREDECESSOR_CATALOG_SEMANTIC_SHA256,
        },
        "scope": "agent-tool-reliability-unified-evaluation-catalog-v2",
        "source_count": len(SOURCE_SPECS),
        "source_inventory": source_inventory,
        "sources_sha256": hashlib.sha256(
            v1._canonical_json_bytes(source_inventory)
        ).hexdigest(),
        "status": "complete",
    }
    catalog["semantic_sha256"] = v1._semantic_sha256(catalog)
    v1._scan_raw_free(catalog)
    return catalog


def render_markdown(catalog: Mapping[str, Any]) -> bytes:
    lines = [
        "# Unified Evaluation Catalog v2",
        "",
        "이 catalog는 immutable v1의 9개 source에 BFCL failure-aware confirmation을 열 번째 source로 추가한다.",
        "서로 다른 population과 scientific role을 같은 schema로 표시하지만 cross-population winner를 고르지 않는다.",
        "Row-level prediction이나 새 performance metric은 만들지 않고 committed aggregate 대수만 검증한다.",
        "",
        "```mermaid",
        "flowchart LR",
        '    A["Catalog v1 · 9 immutable results"] --> B["Exact hash + semantic verification"]',
        '    C["BFCL committed confirmation"] --> B',
        '    B --> D["Source-specific adapters"]',
        '    D --> E["10 uniform experiment records"]',
        '    E --> F["Catalog v2 JSON + Markdown"]',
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
        "7. BFCL Phase 11은 content-blind하게 고른 479행 routing-only confirmation이며 tool execution이나 answer correctness가 아니다.",
        "8. ToolFailBench와 BFCL 수치의 방향이 달라도 population을 합치거나 사후 policy winner를 선택하지 않는다.",
        "",
        f"Predecessor catalog JSON SHA-256: `{PREDECESSOR_CATALOG_JSON_SHA256}`",
        f"Source inventory SHA-256: `{catalog['sources_sha256']}`",
        f"Catalog semantic SHA-256: `{catalog['semantic_sha256']}`",
        "",
    ])
    return "\n".join(lines).encode("utf-8")


def write_catalog(root: Path = PROJECT_ROOT) -> tuple[Path, Path]:
    catalog = build_catalog(load_sources(root))
    catalog_path = root / CATALOG_RELATIVE_PATH
    markdown_path = root / MARKDOWN_RELATIVE_PATH
    v1._publish_no_clobber(
        catalog_path, v1._canonical_json_bytes(catalog) + b"\n", root
    )
    v1._publish_no_clobber(markdown_path, render_markdown(catalog), root)
    return catalog_path, markdown_path


def verify_catalog(root: Path = PROJECT_ROOT) -> tuple[Path, Path]:
    expected = build_catalog(load_sources(root))
    catalog_path = root / CATALOG_RELATIVE_PATH
    markdown_path = root / MARKDOWN_RELATIVE_PATH
    v1._assert_path(catalog_path, root, must_exist=True)
    v1._assert_path(markdown_path, root, must_exist=True)
    actual = v1._load_json(catalog_path)
    if v1._canonical_json_bytes(actual) != v1._canonical_json_bytes(expected):
        raise UnifiedEvalHarnessV2Error("evaluation catalog v2 differs")
    if markdown_path.read_bytes() != render_markdown(expected):
        raise UnifiedEvalHarnessV2Error("evaluation Markdown v2 differs")
    return catalog_path, markdown_path
