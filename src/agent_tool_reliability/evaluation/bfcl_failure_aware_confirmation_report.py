"""Render committed BFCL failure-aware confirmation evidence as Markdown."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase11_qwen3_1_7b_bfcl_failure_aware_confirmation.v1.json"
)
OUTPUT_RELATIVE_PATH = (
    "experiments/external_validation/"
    "qwen3_1_7b_bfcl_failure_aware_confirmation.v1.md"
)
INPUT_FILE_SHA256 = (
    "5fca7f3d7dcc6b0a208293471d9d509bfce04db1bdcf91bcd5b3f681cbce197a"
)
INPUT_SEMANTIC_SHA256 = (
    "b3634d95725953d0dbb1f58989c1cf6805fc27c12fb0973d3bfde3cbde3ef71d"
)
PREDECESSOR_COMMIT = "8d242fbc6162b8b959b6069097f5023f262d0817"
ROUTERS = ("probe_router", "prompt_router", "risk_aware_router")
DISPLAY_ROUTERS = ROUTERS
ROUTER_LABELS = {
    "probe_router": "Frozen probe",
    "prompt_router": "Prompt router",
    "risk_aware_router": "Risk-aware",
}
CATEGORIES = (
    ("irrelevance", 239, 239, 0),
    ("multiple", 60, 0, 60),
    ("parallel", 60, 0, 60),
    ("parallel_multiple", 60, 0, 60),
    ("simple", 60, 0, 60),
)
ROUTING_LABELS = (
    ("direct", 239, 239, 0),
    ("tool", 240, 0, 240),
)
METRIC_KEYS = {
    "assigned",
    "balanced_route_accuracy_q12",
    "correct",
    "direct_required_assigned",
    "direct_required_direct",
    "direct_required_direct_rate_q12",
    "false_negative",
    "false_positive",
    "incorrect",
    "null",
    "overall_route_accuracy_q12",
    "predicted_direct",
    "predicted_tool",
    "risk_cost_numerator",
    "risk_cost_per_assigned_q12",
    "tool_required_assigned",
    "tool_required_predicted_tool",
    "tool_required_recall_q12",
    "true_negative",
    "true_positive",
    "valid",
}
Q12_KEYS = {
    "balanced_route_accuracy_q12",
    "direct_required_direct_rate_q12",
    "overall_route_accuracy_q12",
    "risk_cost_per_assigned_q12",
    "tool_required_recall_q12",
}
FORBIDDEN_KEYS = {
    "answer",
    "answers",
    "coefficient",
    "coefficients",
    "decoded_text",
    "feature_values",
    "hidden_states",
    "input_ids",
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
    "scaler_mean",
    "scaler_scale",
    "task_id",
    "task_ids",
    "token_ids",
    "tool_payload",
}


class BFCLFailureAwareConfirmationReportError(RuntimeError):
    """The committed evidence or deterministic report differs."""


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
        raise BFCLFailureAwareConfirmationReportError(
            "report path escapes project root"
        ) from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise BFCLFailureAwareConfirmationReportError(
                    "report path contains symlink"
                )
    if must_exist and not path.is_file():
        raise BFCLFailureAwareConfirmationReportError(
            "required regular file is absent"
        )


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise BFCLFailureAwareConfirmationReportError(
            f"cannot read evidence: {error}"
        ) from error
    if type(value) is not dict:
        raise BFCLFailureAwareConfirmationReportError("evidence must be an object")
    return value


def _scan_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, child in value.items():
            if key in FORBIDDEN_KEYS:
                raise BFCLFailureAwareConfirmationReportError(
                    f"raw field at {path}.{key}"
                )
            _scan_raw_free(child, f"{path}.{key}")
    elif type(value) is list:
        for index, child in enumerate(value):
            _scan_raw_free(child, f"{path}[{index}]")


def _q12(numerator: int, denominator: int) -> str | None:
    if denominator == 0:
        return None
    return format(
        (Decimal(numerator) / Decimal(denominator)).quantize(
            Decimal("0.000000000001"), rounding=ROUND_HALF_EVEN
        ),
        "f",
    )


def _validate_metric(value: Any, *, assigned: int) -> None:
    if type(value) is not dict or set(value) != METRIC_KEYS:
        raise BFCLFailureAwareConfirmationReportError("router metric schema differs")
    for key in METRIC_KEYS - Q12_KEYS:
        if type(value[key]) is not int or value[key] < 0:
            raise BFCLFailureAwareConfirmationReportError(
                "router count type differs"
            )
    if any(
        item is not None and (type(item) is not str or len(item) != 14)
        for item in (value[key] for key in Q12_KEYS)
    ):
        raise BFCLFailureAwareConfirmationReportError("q12 metric type differs")
    if (
        value["assigned"] != assigned
        or value["valid"] + value["null"] != assigned
        or value["correct"] + value["incorrect"] != assigned
        or value["true_negative"] + value["true_positive"] != value["correct"]
        or value["false_negative"] + value["false_positive"]
        != value["incorrect"]
        or value["true_negative"] + value["true_positive"]
        + value["false_negative"] + value["false_positive"] != assigned
        or value["predicted_direct"] + value["predicted_tool"] != value["valid"]
        or value["predicted_direct"]
        > value["true_negative"] + value["false_negative"]
        or value["predicted_tool"]
        > value["true_positive"] + value["false_positive"]
        or value["direct_required_assigned"]
        != value["true_negative"] + value["false_positive"]
        or value["tool_required_assigned"]
        != value["true_positive"] + value["false_negative"]
        or value["direct_required_direct"] != value["true_negative"]
        or value["tool_required_predicted_tool"] != value["true_positive"]
        or value["risk_cost_numerator"]
        != 4 * value["false_negative"] + value["false_positive"]
        or value["overall_route_accuracy_q12"] != _q12(value["correct"], assigned)
        or value["direct_required_direct_rate_q12"]
        != _q12(value["direct_required_direct"], value["direct_required_assigned"])
        or value["tool_required_recall_q12"]
        != _q12(
            value["tool_required_predicted_tool"],
            value["tool_required_assigned"],
        )
        or value["risk_cost_per_assigned_q12"]
        != _q12(value["risk_cost_numerator"], assigned)
    ):
        raise BFCLFailureAwareConfirmationReportError("router metric algebra differs")
    direct_rate = value["direct_required_direct_rate_q12"]
    recall = value["tool_required_recall_q12"]
    expected_balanced: str | None = None
    if direct_rate is not None and recall is not None:
        expected_balanced = str(
            ((
                Decimal(value["direct_required_direct"])
                / Decimal(value["direct_required_assigned"])
                + Decimal(value["tool_required_predicted_tool"])
                / Decimal(value["tool_required_assigned"])
            ) / Decimal(2)).quantize(
                Decimal("0.000000000001"), rounding=ROUND_HALF_EVEN
            )
        )
    if value["balanced_route_accuracy_q12"] != expected_balanced:
        raise BFCLFailureAwareConfirmationReportError(
            "balanced route accuracy differs"
        )


def _validate_group(
    value: Any,
    *,
    expected_value: str,
    assigned: int,
    direct_required: int,
    tool_required: int,
) -> None:
    if (
        type(value) is not dict
        or set(value) != {"routers", "value"}
        or type(value["value"]) is not str
        or value["value"] != expected_value
        or type(value["routers"]) is not dict
        or tuple(value["routers"]) != ROUTERS
    ):
        raise BFCLFailureAwareConfirmationReportError("subgroup envelope differs")
    for router in ROUTERS:
        metric = value["routers"][router]
        _validate_metric(metric, assigned=assigned)
        if (
            metric["direct_required_assigned"] != direct_required
            or metric["tool_required_assigned"] != tool_required
        ):
            raise BFCLFailureAwareConfirmationReportError(
                "subgroup population differs"
            )


def _sum_group_metrics(groups: list[dict[str, Any]], router: str) -> dict[str, int]:
    return {
        key: sum(item["routers"][router][key] for item in groups)
        for key in METRIC_KEYS - Q12_KEYS
    }


def _validate_fixed_envelope(value: Mapping[str, Any]) -> None:
    expected_anchors = {
        "checkpoint_file_sha256": "9b596fbdaff432b2af0eb8003c475f59956765fb3b659961a41dc6171bf50d9b",
        "contract_file_sha256": "942e192a4ba3a5da9180a71ce27c51dc10411c6a9a485b8466c32569fb1fca91",
        "contract_semantic_sha256": "23bc3515de1426013797f8bdc93b0c3ef8abea45909e9d94e59e004e0fec28b8",
        "dataset_fingerprint": "f67e10195f833227c7e5668aa34f5544beb262f7c43852a54def1d7c247d4001",
        "materialization_manifest_file_sha256": "1dde2e79d6281e83c02fd1a8a7df85b86c4e59d1aa9a679e4dbdb16ae59c23df",
    }
    expected_boundaries = {
        "bfcl_answer_correctness_evaluated": False,
        "metric_computed": True,
        "prediction_replay_performed": True,
        "probe_fit_or_refit_performed": False,
        "router_or_threshold_selection_performed": False,
        "tool_execution_performed": False,
    }
    expected_risk_policy = {
        "false_negative_cost": 4,
        "false_positive_cost": 1,
        "high_threshold_inclusive": 0.8,
        "low_threshold_inclusive": 0.2,
        "probability_at_or_above_high": "tool",
        "probability_at_or_below_low": "direct",
        "prompt_null_in_open_interval": "tool_fail_safe",
        "secondary_check_in_open_interval": "fixed_prompt_router",
    }
    expected_routers = {
        "probe_c": 0.0001,
        "probe_candidate_index": 4,
        "probe_positive_class": 1,
        "probe_threshold_inclusive": 0.5,
        "prompt_parser": "ASCII_trim_then_exact_TOOL_or_DIRECT_else_null",
        "threshold_or_policy_search_on_bfcl": False,
    }
    expected_local_report = {
        "file_sha256": "456a33de5dc22257ae63bc8d2209abc4da542937a39c7cfe5b5bef6d539144f2",
        "relative_path": "experiments/local/phase11/qwen3_1_7b/bfcl_failure_aware_confirmation_evaluation_v1/result.v1.json",
        "size_bytes": 395828,
    }
    expected_execution = {
        "execution_commit": "b26e5a7fe7573615dda96243a689af2a8cdf6d62",
        "execution_tree": "2d8a78cccf67011c96cf48fc46cc3d83bdead3a9",
        "files": {
            "scripts/run_bfcl_failure_aware_confirmation.py": {
                "file_sha256": "5a4fd3fbe910141f071bc5489fe02e6290273ffb29d55ed5fe00f3da080958ca",
                "size_bytes": 5699,
            },
            "src/agent_tool_reliability/agent/bfcl_failure_aware_confirmation.py": {
                "file_sha256": "87d23d34c0965aea1db8245248b3cee915335fd679f216e7a09df0cfedba0dbc",
                "size_bytes": 103636,
            },
        },
        "files_sha256": "1b8c894e49e60b1ba5729d09b89f231021a32e38567a8b0f23761a26392d2494",
        "preregistration_commit": "17ce99c524c3bf4d323702ea0fa91ddd76fd12c7",
        "preregistration_tree": "b1a580f1bffd3f6c84111c204ea71d1ee1186b52",
        "tracked_worktree_clean_before_attempt": True,
    }
    if (
        _canonical_json_bytes(value["anchors"])
        != _canonical_json_bytes(expected_anchors)
        or _canonical_json_bytes(value["boundaries"])
        != _canonical_json_bytes(expected_boundaries)
        or _canonical_json_bytes(value["risk_policy"])
        != _canonical_json_bytes(expected_risk_policy)
        or _canonical_json_bytes(value["routers"])
        != _canonical_json_bytes(expected_routers)
        or _canonical_json_bytes(value["local_report"])
        != _canonical_json_bytes(expected_local_report)
        or _canonical_json_bytes(value["execution"])
        != _canonical_json_bytes(expected_execution)
    ):
        raise BFCLFailureAwareConfirmationReportError("evidence envelope differs")


def _validate_evidence(
    value: Mapping[str, Any], *, require_fixed_semantic: bool = True
) -> None:
    expected_keys = {
        "anchors",
        "boundaries",
        "evidence_version",
        "execution",
        "local_report",
        "metrics",
        "report_semantic_sha256",
        "risk_policy",
        "routers",
        "row_count",
        "scope",
        "semantic_sha256",
        "status",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise BFCLFailureAwareConfirmationReportError("evidence schema differs")
    if (
        type(value["evidence_version"]) is not int
        or value["evidence_version"] != 1
        or type(value["row_count"]) is not int
        or value["row_count"] != 479
        or value["scope"]
        != "phase11-bfcl-failure-aware-confirmation-v1-evaluation-evidence"
        or value["status"] != "complete"
        or value["report_semantic_sha256"]
        != "f979cd1a696dd7186a5dbd6b1d6c8c383dc887c6f2617eba6b8d52627ac07e20"
        or value["semantic_sha256"] != _semantic_sha256(value)
        or (
            require_fixed_semantic
            and value["semantic_sha256"] != INPUT_SEMANTIC_SHA256
        )
    ):
        raise BFCLFailureAwareConfirmationReportError("evidence envelope differs")
    _validate_fixed_envelope(value)
    metrics = value["metrics"]
    if type(metrics) is not dict or set(metrics) != {
        "overall",
        "pairwise_same_row_correctness",
        "subgroups",
        "uncertainty_band_counts",
    }:
        raise BFCLFailureAwareConfirmationReportError("metric inventory differs")
    overall = metrics["overall"]
    if type(overall) is not dict or tuple(overall) != ROUTERS:
        raise BFCLFailureAwareConfirmationReportError(
            "overall router inventory differs"
        )
    for router in ROUTERS:
        _validate_metric(overall[router], assigned=479)
        if (
            overall[router]["direct_required_assigned"] != 239
            or overall[router]["tool_required_assigned"] != 240
        ):
            raise BFCLFailureAwareConfirmationReportError(
                "overall population differs"
            )
    pairs = metrics["pairwise_same_row_correctness"]
    expected_pairs = (
        ("probe_router", "risk_aware_router"),
        ("prompt_router", "risk_aware_router"),
        ("probe_router", "prompt_router"),
    )
    if type(pairs) is not list or len(pairs) != len(expected_pairs):
        raise BFCLFailureAwareConfirmationReportError("pairwise inventory differs")
    for item, (left, right) in zip(pairs, expected_pairs, strict=True):
        if type(item) is not dict or set(item) != {
            "both_correct",
            "both_incorrect",
            "left",
            "left_only_correct",
            "right",
            "right_only_correct",
        }:
            raise BFCLFailureAwareConfirmationReportError("pairwise schema differs")
        counts = (
            item["both_correct"],
            item["both_incorrect"],
            item["left_only_correct"],
            item["right_only_correct"],
        )
        if (
            item["left"] != left
            or item["right"] != right
            or any(type(count) is not int or count < 0 for count in counts)
            or sum(counts) != 479
            or item["both_correct"] + item["left_only_correct"]
            != overall[left]["correct"]
            or item["both_correct"] + item["right_only_correct"]
            != overall[right]["correct"]
        ):
            raise BFCLFailureAwareConfirmationReportError("pairwise algebra differs")
    subgroups = metrics["subgroups"]
    if type(subgroups) is not dict or set(subgroups) != {
        "category",
        "routing_label",
    }:
        raise BFCLFailureAwareConfirmationReportError("subgroup inventory differs")
    categories = subgroups["category"]
    labels = subgroups["routing_label"]
    if type(categories) is not list or len(categories) != len(CATEGORIES):
        raise BFCLFailureAwareConfirmationReportError("category inventory differs")
    if type(labels) is not list or len(labels) != len(ROUTING_LABELS):
        raise BFCLFailureAwareConfirmationReportError(
            "routing-label inventory differs"
        )
    for item, (name, assigned, direct, tool) in zip(
        categories, CATEGORIES, strict=True
    ):
        _validate_group(
            item,
            expected_value=name,
            assigned=assigned,
            direct_required=direct,
            tool_required=tool,
        )
    for item, (name, assigned, direct, tool) in zip(
        labels, ROUTING_LABELS, strict=True
    ):
        _validate_group(
            item,
            expected_value=name,
            assigned=assigned,
            direct_required=direct,
            tool_required=tool,
        )
    expected_counts_by_router = {
        router: {
            key: overall[router][key] for key in METRIC_KEYS - Q12_KEYS
        }
        for router in ROUTERS
    }
    for router in ROUTERS:
        if _sum_group_metrics(categories, router) != expected_counts_by_router[router]:
            raise BFCLFailureAwareConfirmationReportError(
                "category aggregate differs"
            )
        if _sum_group_metrics(labels, router) != expected_counts_by_router[router]:
            raise BFCLFailureAwareConfirmationReportError(
                "routing-label aggregate differs"
            )
    bands = metrics["uncertainty_band_counts"]
    expected_bands = {
        "high_probability_tool": 262,
        "low_probability_direct": 14,
        "uncertainty_prompt_null_fail_safe": 9,
        "uncertainty_prompt_secondary": 194,
    }
    if (
        type(bands) is not dict
        or any(type(count) is not int for count in bands.values())
        or _canonical_json_bytes(bands) != _canonical_json_bytes(expected_bands)
        or sum(bands.values()) != 479
    ):
        raise BFCLFailureAwareConfirmationReportError(
            "uncertainty-band counts differ"
        )
    _scan_raw_free(value)


def load_evidence(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    path = root / INPUT_RELATIVE_PATH
    _assert_path(path, root, must_exist=True)
    if _sha256_file(path) != INPUT_FILE_SHA256:
        raise BFCLFailureAwareConfirmationReportError("evidence file hash differs")
    value = _load_json(path)
    _validate_evidence(value)
    return value


def _cell(metric: Mapping[str, Any]) -> str:
    return (
        f"{metric['correct']}/{metric['assigned']} "
        f"(`{metric['overall_route_accuracy_q12']}`)"
    )


def build_markdown(value: Mapping[str, Any]) -> bytes:
    metrics = value["metrics"]
    overall = metrics["overall"]
    categories = metrics["subgroups"]["category"]
    labels = metrics["subgroups"]["routing_label"]
    pairs = metrics["pairwise_same_row_correctness"]
    bands = metrics["uncertainty_band_counts"]
    lines = [
        "# Qwen3-1.7B BFCL failure-aware 479-row confirmation",
        "",
        "## 결론",
        "",
        "사전등록한 risk-aware router는 BFCL에서 frozen linear probe보다 나았지만,",
        "fixed prompt router보다 나빴다. Overall accuracy는 probe/prompt/risk-aware",
        "`0.549060542797 / 0.847599164927 / 0.716075156576`, FN:FP=4:1 cost는",
        "`0.638830897704 / 0.327766179541 / 0.340292275574`다. 결과를 본 뒤",
        "threshold, prompt, router 또는 winner를 선택하지 않는다.",
        "",
        "```mermaid",
        "flowchart LR",
        '    A["Committed BFCL 479-row materialization"] --> B["Frozen probe · threshold 0.5"]',
        '    A --> C["Fixed prompt router"]',
        '    B --> D["Risk-aware · p≤0.2 direct · p≥0.8 tool"]',
        '    C --> D',
        '    B --> E["Committed raw-free aggregate evidence"]',
        '    C --> E',
        '    D --> E',
        '    E --> F["Independent descriptive confirmation · no retuning"]',
        "```",
        "",
        "## Overall routing metrics",
        "",
        "| Router | Accuracy | Balanced accuracy | Tool recall | Direct rate | FN | FP | 4×FN+FP / 479 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for router in DISPLAY_ROUTERS:
        item = overall[router]
        lines.append(
            f"| {ROUTER_LABELS[router]} | `{item['overall_route_accuracy_q12']}` | "
            f"`{item['balanced_route_accuracy_q12']}` | "
            f"`{item['tool_required_recall_q12']}` | "
            f"`{item['direct_required_direct_rate_q12']}` | "
            f"{item['false_negative']} | {item['false_positive']} | "
            f"`{item['risk_cost_per_assigned_q12']}` |"
        )
    lines.extend([
        "",
        "Prompt-router null 13개는 true routing label에 따라 FN 또는 FP인 incorrect로 유지한다.",
        "Risk cost는 사전등록대로 그 false negative와 false positive에 `4:1` 비용을 적용한다.",
        "",
        "## Same-row correctness",
        "",
        "| Left | Right | Both correct | Left only | Right only | Both incorrect |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for item in pairs:
        lines.append(
            f"| {ROUTER_LABELS[item['left']]} | {ROUTER_LABELS[item['right']]} | "
            f"{item['both_correct']} | {item['left_only_correct']} | "
            f"{item['right_only_correct']} | {item['both_incorrect']} |"
        )
    lines.extend([
        "",
        "Probe 대비 risk-aware-only correct는 86, probe-only correct는 6이다. Prompt 대비로는",
        "prompt-only correct 84, risk-aware-only correct 21이므로 두 비교의 방향이 서로 다르다.",
        "",
        "## Probability bands",
        "",
        "| Fixed branch | Rows | Share |",
        "|---|---:|---:|",
        f"| `p≤0.2` direct | {bands['low_probability_direct']} | `{_q12(bands['low_probability_direct'], 479)}` |",
        f"| `0.2<p<0.8` prompt secondary | {bands['uncertainty_prompt_secondary']} | `{_q12(bands['uncertainty_prompt_secondary'], 479)}` |",
        f"| uncertainty prompt null → tool | {bands['uncertainty_prompt_null_fail_safe']} | `{_q12(bands['uncertainty_prompt_null_fail_safe'], 479)}` |",
        f"| `p≥0.8` tool | {bands['high_probability_tool']} | `{_q12(bands['high_probability_tool'], 479)}` |",
        "",
        "## BFCL category subgroup",
        "",
        "각 cell은 correct/assigned와 q12 accuracy다.",
        "",
        "| Category | Probe | Prompt | Risk-aware |",
        "|---|---:|---:|---:|",
    ])
    for item in categories:
        routers = item["routers"]
        lines.append(
            f"| {item['value']} | {_cell(routers['probe_router'])} | "
            f"{_cell(routers['prompt_router'])} | "
            f"{_cell(routers['risk_aware_router'])} |"
        )
    lines.extend([
        "",
        "`parallel`과 `parallel_multiple`에서 risk-aware는 각각 `60/60`을 맞혔다.",
        "Direct-required `irrelevance`에서는 prompt `194/239`, risk-aware `112/239`,",
        "probe `53/239`로 불필요한 tool route 차이가 크게 나타났다.",
        "",
        "## Routing-label subgroup",
        "",
        "| Required route | Probe | Prompt | Risk-aware |",
        "|---|---:|---:|---:|",
    ])
    for item in labels:
        routers = item["routers"]
        lines.append(
            f"| {item['value']} | {_cell(routers['probe_router'])} | "
            f"{_cell(routers['prompt_router'])} | "
            f"{_cell(routers['risk_aware_router'])} |"
        )
    lines.extend([
        "",
        "## Interpretation boundary",
        "",
        "- 결과를 본 뒤 threshold, prompt, risk rule, router 또는 winner를 선택하지 않았다.",
        "- Actual tool을 실행하지 않았으므로 end-to-end task success가 아니다.",
        "- BFCL answer correctness나 official leaderboard score를 계산하지 않았다.",
        "- BFCL routing label은 이 프로젝트가 사전등록한 route-necessity heuristic이다.",
        "- ToolFailBench와 BFCL의 상반된 probe-vs-risk 결과는 population dependence를 보여 주지만 보편적 인과를 증명하지 않는다.",
        "- 보고서에는 row ID, prediction/probability/logit, prompt, output, hidden value가 없다.",
        "- 이 Markdown은 row-level prediction이나 새 performance metric을 만들지 않고 committed aggregate 대수만 검증한다.",
        "",
        f"Source evidence SHA-256: `{INPUT_FILE_SHA256}`",
        f"Source semantic SHA-256: `{INPUT_SEMANTIC_SHA256}`",
        f"Predecessor result commit: `{PREDECESSOR_COMMIT}`",
        "",
    ])
    return "\n".join(lines).encode("utf-8")


def _fixed_output(root: Path) -> Path:
    return root / OUTPUT_RELATIVE_PATH


def write_report(root: Path = PROJECT_ROOT) -> Path:
    payload = build_markdown(load_evidence(root))
    output = _fixed_output(root)
    _assert_path(output, root, must_exist=False)
    if output.exists() or output.is_symlink():
        if output.is_file() and not output.is_symlink() and output.read_bytes() == payload:
            return output
        raise BFCLFailureAwareConfirmationReportError(
            "refusing to overwrite report"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    _assert_path(output.parent, root, must_exist=False)
    candidate = output.with_name(f".{output.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise BFCLFailureAwareConfirmationReportError(
            "orphan report candidate exists"
        )
    descriptor = os.open(candidate, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(candidate, output, follow_symlinks=False)
        except FileExistsError as error:
            raise BFCLFailureAwareConfirmationReportError(
                "report publish lost race"
            ) from error
        directory = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        candidate.unlink(missing_ok=True)
    return output


def verify_report(root: Path = PROJECT_ROOT) -> Path:
    payload = build_markdown(load_evidence(root))
    output = _fixed_output(root)
    _assert_path(output, root, must_exist=True)
    if output.read_bytes() != payload:
        raise BFCLFailureAwareConfirmationReportError("Markdown report differs")
    return output
