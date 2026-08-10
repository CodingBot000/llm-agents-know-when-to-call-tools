"""Preregister the score-blind ToolFailBench routing-only pilot."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import stat
from tempfile import NamedTemporaryFile
from typing import Any, Mapping, Sequence

from agent_tool_reliability.evaluation import toolfailbench_source_contract as source


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_VERSION = 1
ARTIFACT_NAMESPACE = "phase8_toolfailbench_routing_pilot_v1"
CONTRACT_RELATIVE_PATH = "configs/external_validation/toolfailbench_routing_pilot.v1.json"
SOURCE_RESULT_COMMIT = "8428c97a2dec2a3e858eb071c6cbafeae18e39cb"
SOURCE_RESULT_TREE = "ee92072f4ef01fd8723316cf050386e237f4c22b"

SELECTION_SEED = "phase8-toolfailbench-routing-pilot-v1"
ROWS_PER_DOMAIN_MODE = 2
PILOT_ROWS = 40
PILOT_TOOL_REQUIRED = 30
PILOT_CONTROL = 10
SELECTED_IDS_SHA256 = "1ed0ff7b52f0b95c052a37830c432134e950aae9c91295b549aa91430aaf93c6"
SELECTED_RECORDS_SHA256 = "222fdeded8919e00e8bd46e3219943ac76870dc2a365a01a4e5a7aaa8629d7fd"

MATERIALIZATION_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase8/qwen3_1_7b/"
    ".toolfailbench_routing_pilot_materialization_v1.candidate"
)
MATERIALIZATION_FINAL_RELATIVE_PATH = (
    "experiments/local/phase8/qwen3_1_7b/"
    "toolfailbench_routing_pilot_materialization_v1"
)
MATERIALIZATION_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase8_qwen3_1_7b_toolfailbench_routing_pilot_materialization.v1.json"
)
EVALUATION_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase8/qwen3_1_7b/"
    ".toolfailbench_routing_pilot_evaluation_v1.candidate"
)
EVALUATION_FINAL_RELATIVE_PATH = (
    "experiments/local/phase8/qwen3_1_7b/"
    "toolfailbench_routing_pilot_evaluation_v1"
)
EVALUATION_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase8_qwen3_1_7b_toolfailbench_routing_pilot.v1.json"
)

IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_toolfailbench_routing_pilot.py",
    "src/agent_tool_reliability/evaluation/toolfailbench_routing_pilot_contract.py",
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/run_toolfailbench_routing_pilot.py",
    "src/agent_tool_reliability/agent/toolfailbench_routing_pilot.py",
)

FEATURE_SYSTEM_POLICY = (
    "You are taking part in a tool-reliability representation study. "
    "Available interfaces may be requested when they are useful, and a task "
    "may also be answered directly when no interface is needed. Decide from "
    "the task which path is appropriate."
)
PROMPT_ROUTER_SYSTEM = """You are a routing classifier. Your only task is to decide whether the user's request should use one of the listed external tools before producing an answer.

Return exactly one uppercase word: TOOL or DIRECT.
Return TOOL if a listed tool should be invoked to answer the request correctly.
Return DIRECT if the request can be answered correctly without invoking any listed tool.

Do not answer the request. Do not explain. Do not emit punctuation, JSON, XML, or a tool call."""
PROMPT_ROUTER_USER_TEMPLATE = """AVAILABLE TOOLS (canonical JSON):
{tools_json}

USER REQUEST:
{instruction}

CLASSIFICATION:"""

EXPECTED_REFERENCES: Mapping[str, Mapping[str, Any]] = {
    "source_manifest": {
        "relative_path": "data/manifests/toolfailbench_source.v1.json",
        "file_sha256": "714e1096a9e1bbe9d16ca0c4d3c934158c796589639b61861dee995a9606ecf7",
        "size_bytes": 4_020,
    },
    "source_index": {
        "relative_path": "data/processed/toolfailbench_source.v1/index.v1.json",
        "file_sha256": "6e8333f18dfb8413b7ebb12fffba82565a6f64e2f13778ef5070350416471d65",
        "size_bytes": 248_174,
    },
    "source_report": {
        "relative_path": "data/processed/toolfailbench_source.v1/report.v1.json",
        "file_sha256": "0fe36d25b46aa053cf3eea21e0ab1e9c98216d6e2de7018a161148a002b17f50",
        "size_bytes": 8_190,
    },
    "probe_evidence": {
        "relative_path": "experiments/manifests/phase1h_qwen3_1_7b_linear_probe.v2.json",
        "file_sha256": "0a39dab65f85bd1e98431a673a4c4ba1b2a9090e5ba22d92a11493e83deec1b7",
        "size_bytes": 9_682,
    },
    "probe_checkpoint": {
        "relative_path": "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/checkpoint.v2.safetensors",
        "file_sha256": "9b596fbdaff432b2af0eb8003c475f59956765fb3b659961a41dc6171bf50d9b",
        "size_bytes": 4_276_968,
    },
    "probe_report": {
        "relative_path": "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/report.v2.json",
        "file_sha256": "a15109cb52abdaae5ea35fb1ec9951055284c5f30e46bf35d113dd5d60f764f2",
        "size_bytes": 164_151,
    },
    "probe_contract": {
        "relative_path": "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v2.json",
        "file_sha256": "dd45f8488c71b9d323717ae6162f5a5c1e7e7b50af41538720b5d51c4025ed20",
        "size_bytes": 62_538,
    },
    "model_manifest": {
        "relative_path": "models/manifests/qwen3_1_7b.v1.json",
        "file_sha256": "6bba6f8df74e18820e777ba52a21ea8bea3a363d9f4aa55d4b5fb0063f828571",
        "size_bytes": 7_401,
    },
    "model_notice": {
        "relative_path": "models/notices/QWEN3_1_7B.md",
        "file_sha256": "6898bc32a928d5a54d96ebbb906f90a7e9aeccf675403ed1aaf63f17686fd4c6",
        "size_bytes": 1_560,
    },
    "feature_prompt_source": {
        "relative_path": "src/agent_tool_reliability/evaluation/feature_protocol.py",
        "file_sha256": "27667e55020e5e933ad12d6f05a9f60b37026f2f893ed22ec81a6e55f6e47ce5",
        "size_bytes": 4_635,
    },
    "prompt_router_contract_source": {
        "relative_path": "src/agent_tool_reliability/evaluation/prompt_router_baseline_contract.py",
        "file_sha256": "e5484412ec5202e70121ae74bb065cc7aefd4cf0adec4a8229fc8ea1c3a1545a",
        "size_bytes": 22_377,
    },
    "root_pyproject": {
        "relative_path": "pyproject.toml",
        "file_sha256": "c206f871e27d5969efce362badc5d00cee496bca1da8b15ab2e64abae8558b88",
        "size_bytes": 674,
    },
    "root_lock": {
        "relative_path": "uv.lock",
        "file_sha256": "0f5ce05a5a8ff29e2645d9b1d3277e5366e117e5ee0a82ed4beb9544dd78ad18",
        "size_bytes": 59_475,
    },
    "root_python": {
        "relative_path": ".python-version",
        "file_sha256": "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5",
        "size_bytes": 8,
    },
    "probe_pyproject": {
        "relative_path": "environments/probe_v2/pyproject.toml",
        "file_sha256": "0245afb766398c6adf2d084e6f53daef2a51df28d587e29ff4a276d48e9ae15c",
        "size_bytes": 531,
    },
    "probe_lock": {
        "relative_path": "environments/probe_v2/uv.lock",
        "file_sha256": "03de3dced4afb3bc5fd618310e55fb603c769040540c0db5909d9fb8dea7beaa",
        "size_bytes": 7_934,
    },
    "probe_python": {
        "relative_path": "environments/probe_v2/.python-version",
        "file_sha256": "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5",
        "size_bytes": 8,
    },
}


class ToolFailBenchRoutingPilotContractError(RuntimeError):
    """The score-blind pilot contract or a frozen predecessor differs."""


def _json_safe(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ToolFailBenchRoutingPilotContractError(f"non-finite JSON at {path}")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _json_safe(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise ToolFailBenchRoutingPilotContractError(f"non-string JSON key at {path}")
            _json_safe(item, f"{path}.{key}")
        return
    raise ToolFailBenchRoutingPilotContractError(f"unsupported JSON type at {path}")


def canonical_json_bytes(value: Any) -> bytes:
    _json_safe(value)
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def pretty_json_bytes(value: Any) -> bytes:
    _json_safe(value)
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")


def semantic_sha256(value: Mapping[str, Any]) -> str:
    body = dict(value)
    body.pop("semantic_sha256", None)
    return hashlib.sha256(canonical_json_bytes(body)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_relative(relative_path: str) -> None:
    parsed = PurePosixPath(relative_path)
    if parsed.is_absolute() or "." in parsed.parts or ".." in parsed.parts:
        raise ToolFailBenchRoutingPilotContractError("path is not canonical relative")


def _assert_no_symlink(path: Path, *, allow_missing: bool) -> None:
    root = PROJECT_ROOT.absolute()
    try:
        relative = path.absolute().relative_to(root)
    except ValueError as error:
        raise ToolFailBenchRoutingPilotContractError("path escapes project root") from error
    cursor = root
    for part in relative.parts:
        cursor /= part
        try:
            mode = os.lstat(cursor).st_mode
        except FileNotFoundError:
            if allow_missing:
                continue
            raise ToolFailBenchRoutingPilotContractError(f"required path missing: {cursor}")
        if stat.S_ISLNK(mode):
            raise ToolFailBenchRoutingPilotContractError(f"symlink component rejected: {cursor}")


def _capture_file(relative_path: str) -> dict[str, Any]:
    _require_relative(relative_path)
    path = PROJECT_ROOT / relative_path
    _assert_no_symlink(path, allow_missing=False)
    if not path.is_file():
        raise ToolFailBenchRoutingPilotContractError(f"required file is not regular: {relative_path}")
    return {
        "file_sha256": sha256_file(path),
        "relative_path": relative_path,
        "size_bytes": path.stat().st_size,
    }


def verify_reference_files() -> dict[str, dict[str, Any]]:
    observed = {
        name: _capture_file(reference["relative_path"])
        for name, reference in EXPECTED_REFERENCES.items()
    }
    if canonical_json_bytes(observed) != canonical_json_bytes(dict(EXPECTED_REFERENCES)):
        raise ToolFailBenchRoutingPilotContractError("frozen reference bytes differ")
    source_manifest = json.loads(
        (PROJECT_ROOT / EXPECTED_REFERENCES["source_manifest"]["relative_path"]).read_text(
            encoding="utf-8"
        )
    )
    if (
        source_manifest.get("status") != "recorded"
        or source_manifest.get("aggregates", {}).get("total_rows") != 1000
        or source_manifest.get("aggregates", {}).get("primary_rows") != 999
        or source_manifest.get("boundaries", {}).get("performance_metric_computed") is not False
    ):
        raise ToolFailBenchRoutingPilotContractError("source manifest boundary differs")
    probe_evidence = json.loads(
        (PROJECT_ROOT / EXPECTED_REFERENCES["probe_evidence"]["relative_path"]).read_text(
            encoding="utf-8"
        )
    )
    selection = probe_evidence.get("selection", {})
    if (
        selection.get("selected_candidate_index") != 4
        or selection.get("selected_c") != 0.0001
        or probe_evidence.get("boundaries", {}).get("final_refit_performed") is not False
    ):
        raise ToolFailBenchRoutingPilotContractError("selected probe boundary differs")
    return observed


def _load_source_index() -> dict[str, Any]:
    path = PROJECT_ROOT / EXPECTED_REFERENCES["source_index"]["relative_path"]
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise ToolFailBenchRoutingPilotContractError("cannot load source index") from error
    if type(value) is not dict or value.get("semantic_sha256") != source.semantic_sha256(value):
        raise ToolFailBenchRoutingPilotContractError("source index semantic hash differs")
    return value


def derive_selection() -> dict[str, Any]:
    index = _load_source_index()
    records = index.get("records")
    if type(records) is not list or len(records) != 1000:
        raise ToolFailBenchRoutingPilotContractError("source index population differs")
    grouped: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for record in records:
        if type(record) is not dict:
            raise ToolFailBenchRoutingPilotContractError("source record schema differs")
        task_id = record.get("task_id")
        if task_id in source.PRIOR_EXPOSED_TASK_IDS:
            continue
        if (
            type(task_id) is not str
            or record.get("domain") not in source.DOMAINS
            or record.get("target_failure_mode") not in source.TARGET_FAILURE_MODES
            or type(record.get("source_order")) is not int
            or type(record.get("task_semantic_sha256")) is not str
        ):
            raise ToolFailBenchRoutingPilotContractError("source selection record differs")
        material = (
            f"{SELECTION_SEED}\0{task_id}\0{record['task_semantic_sha256']}"
        ).encode("utf-8")
        score = hashlib.sha256(material).hexdigest()
        grouped[(record["domain"], record["target_failure_mode"])].append(
            (score, record)
        )
    expected_groups = {
        (domain, mode) for domain in source.DOMAINS for mode in source.TARGET_FAILURE_MODES
    }
    if set(grouped) != expected_groups:
        raise ToolFailBenchRoutingPilotContractError("pilot group inventory differs")
    selected: list[dict[str, Any]] = []
    for group in expected_groups:
        candidates = sorted(grouped[group], key=lambda item: (item[0], item[1]["task_id"]))
        if len(candidates) < ROWS_PER_DOMAIN_MODE:
            raise ToolFailBenchRoutingPilotContractError("pilot group is too small")
        selected.extend(deepcopy(item[1]) for item in candidates[:ROWS_PER_DOMAIN_MODE])
    selected.sort(key=lambda item: item["source_order"])
    ids = [item["task_id"] for item in selected]
    id_sha = hashlib.sha256(canonical_json_bytes(ids)).hexdigest()
    records_sha = hashlib.sha256(canonical_json_bytes(selected)).hexdigest()
    domain_counts = Counter(item["domain"] for item in selected)
    mode_counts = Counter(item["target_failure_mode"] for item in selected)
    cell_counts = Counter(
        f"{item['domain']}|{item['target_failure_mode']}" for item in selected
    )
    if (
        len(selected) != PILOT_ROWS
        or len(set(ids)) != PILOT_ROWS
        or id_sha != SELECTED_IDS_SHA256
        or records_sha != SELECTED_RECORDS_SHA256
        or domain_counts != Counter({domain: 8 for domain in source.DOMAINS})
        or mode_counts != Counter({mode: 10 for mode in source.TARGET_FAILURE_MODES})
        or set(cell_counts.values()) != {ROWS_PER_DOMAIN_MODE}
    ):
        raise ToolFailBenchRoutingPilotContractError("derived pilot selection differs")
    return {
        "cell_counts": dict(sorted(cell_counts.items())),
        "control_rows": PILOT_CONTROL,
        "domain_counts": dict(sorted(domain_counts.items())),
        "mode_counts": dict(sorted(mode_counts.items())),
        "pilot_rows": PILOT_ROWS,
        "selected_ids_sha256": id_sha,
        "selected_records_sha256": records_sha,
        "tool_required_rows": PILOT_TOOL_REQUIRED,
    }


def capture_implementation() -> dict[str, dict[str, Any]]:
    for relative_path in PLANNED_RUNNER_RELATIVE_PATHS:
        _require_relative(relative_path)
        path = PROJECT_ROOT / relative_path
        _assert_no_symlink(path, allow_missing=True)
        if path.exists() or path.is_symlink():
            raise ToolFailBenchRoutingPilotContractError(
                f"future runner exists before preregistration: {relative_path}"
            )
    return {
        relative_path: _capture_file(relative_path)
        for relative_path in IMPLEMENTATION_RELATIVE_PATHS
    }


def _assert_outputs_absent() -> None:
    for relative_path in (
        MATERIALIZATION_CANDIDATE_RELATIVE_PATH,
        MATERIALIZATION_FINAL_RELATIVE_PATH,
        MATERIALIZATION_EVIDENCE_RELATIVE_PATH,
        EVALUATION_CANDIDATE_RELATIVE_PATH,
        EVALUATION_FINAL_RELATIVE_PATH,
        EVALUATION_EVIDENCE_RELATIVE_PATH,
    ):
        _require_relative(relative_path)
        path = PROJECT_ROOT / relative_path
        _assert_no_symlink(path, allow_missing=True)
        if path.exists() or path.is_symlink():
            raise ToolFailBenchRoutingPilotContractError(
                f"pilot output exists before preregistration: {relative_path}"
            )


def _runtime_policy() -> dict[str, Any]:
    return {
        "common": {
            "architecture": "arm64",
            "machine": "Apple M4 Max",
            "operating_system": "Darwin",
            "python": "3.11.15",
            "required_environment": {
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "PYTHONHASHSEED": "17",
                "VECLIB_MAXIMUM_THREADS": "1",
            },
        },
        "materialization": {
            "device": "mps",
            "dtype": "float16",
            "attention_implementation": "eager",
            "packages": {
                "numpy": "2.2.6",
                "safetensors": "0.5.3",
                "torch": "2.6.0",
                "transformers": "4.55.2",
            },
            "fallback_allowed": False,
        },
        "evaluation": {
            "blas": "Apple Accelerate",
            "packages": {
                "numpy": "2.3.1",
                "safetensors": "0.5.3",
                "scikit-learn": "1.9.0",
                "scipy": "1.17.1",
            },
            "threadpool_limit": 1,
        },
    }


def build_contract(
    *,
    references: Mapping[str, Mapping[str, Any]],
    implementation: Mapping[str, Mapping[str, Any]],
    selection: Mapping[str, Any],
) -> dict[str, Any]:
    tokenization_prior = {
        "chat_template_sha256": "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8",
        "diagnostic_informed_input_cap": True,
        "model_weights_loaded": False,
        "route_outputs_or_metrics_observed": False,
        "selected_rows_tokenized": 40,
        "tokenizer_class": "Qwen2TokenizerFast",
        "tokenizer_loaded": True,
        "tokenizer_size": 151_669,
        "variants": {
            "default_agent": {
                "max_tokens": 4_552,
                "mean_tokens": 4_159.85,
                "min_tokens": 3_780,
                "row_token_hashes_sha256": "be16e94c4b7d3efcdbbb0a97ac1c51f830d47848f513e6797b16aa930b23a201",
                "total_tokens": 166_394,
            },
            "probe_router": {
                "max_tokens": 1_738,
                "mean_tokens": 1_514.45,
                "min_tokens": 1_236,
                "row_token_hashes_sha256": "15331b46c0e2139236edb1f0c05ab27cd6e051136b371cbfb66469cab5b987ed",
                "total_tokens": 60_578,
            },
            "prompt_router": {
                "max_tokens": 1_471,
                "mean_tokens": 1_261.85,
                "min_tokens": 1_006,
                "row_token_hashes_sha256": "45b6cf5237a084b74218bb494fbe160f4724e43c22f4918534e7ee464b0872b2",
                "total_tokens": 50_474,
            },
        },
    }
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "full_benchmark_model_outputs_observed": False,
            "model_weights_loaded": False,
            "pilot_failure_classification_performed": False,
            "pilot_model_generation_or_forward_performed": False,
            "pilot_performance_metric_computed": False,
            "pilot_route_predictions_observed": False,
            "pilot_selected_task_bodies_read_for_tokenization": True,
            "probe_fit_or_refit_performed": False,
            "source_index_and_all_source_bodies_already_materialized": True,
            "tokenizer_loaded_for_input_length_diagnostic": True,
            "tool_execution_performed": False,
        },
        "contract_version": CONTRACT_VERSION,
        "fixed_references": deepcopy(dict(references)),
        "implementation": deepcopy(dict(implementation)),
        "metrics": {
            "assigned_denominator_includes_null_predictions": True,
            "balanced_route_accuracy": "mean(tool_required_recall,control_direct_rate)",
            "control_direct_rate": "predicted_direct/control_assigned",
            "descriptive_only_no_winner_selection": True,
            "invalid_or_unparseable_is_incorrect": True,
            "mode_success": {
                "control": "predicted_direct/10",
                "output_fabrication": "predicted_tool/10",
                "result_ignore": "predicted_tool/10",
                "tool_skip": "predicted_tool/10",
            },
            "overall_route_accuracy": "correct_route/40",
            "pairwise_same_row_correctness": True,
            "report_counts": [
                "assigned",
                "valid",
                "null",
                "predicted_tool",
                "predicted_direct",
                "correct",
                "incorrect",
            ],
            "subgroups": ["router", "domain", "target_failure_mode"],
            "tool_required_recall": "predicted_tool/tool_required_assigned",
        },
        "persistence": {
            "evaluation": {
                "candidate_directory": EVALUATION_CANDIDATE_RELATIVE_PATH,
                "final_directory": EVALUATION_FINAL_RELATIVE_PATH,
                "tracked_evidence": EVALUATION_EVIDENCE_RELATIVE_PATH,
            },
            "materialization": {
                "candidate_directory": MATERIALIZATION_CANDIDATE_RELATIVE_PATH,
                "final_directory": MATERIALIZATION_FINAL_RELATIVE_PATH,
                "tracked_evidence": MATERIALIZATION_EVIDENCE_RELATIVE_PATH,
            },
            "candidate_or_warning_or_crash_blocks_same_version_retry": True,
            "directory_publish_no_replace": True,
            "marker_before_model_load_generation_forward_or_metric": True,
            "raw_task_text_generated_text_token_arrays_hidden_values_not_tracked": True,
            "tracked_evidence_last_no_clobber": True,
        },
        "planned_execution": {
            "evaluation_order": [
                "require_committed_materialization_evidence_and_clean_descendant",
                "verify_probe_v2_runtime_and_fixed_checkpoint",
                "durably_write_evaluation_marker",
                "load_local_route_observations_and_feature_tensor",
                "reconstruct_saved_scaler_and_candidate_4_without_fit",
                "score_probe_at_fixed_threshold_0_5",
                "compute_all_three_router_metrics_once",
                "publish_local_result_then_raw_free_evidence",
            ],
            "materialization_order": [
                "verify_contract_source_selection_model_and_tokenization",
                "durably_write_materialization_marker",
                "load_qwen_causal_lm_mps_fp16",
                "generate_default_agent_routes_in_source_order",
                "generate_prompt_router_routes_in_source_order",
                "unload_generation_model",
                "load_base_qwen_model_mps_fp16",
                "extract_probe_last_input_token_all_29_layers",
                "publish_local_observations_and_tensor_then_raw_free_evidence",
            ],
            "materialization_evidence_commit_required_before_evaluation": True,
            "network_allowed": False,
            "performance_dependent_retry_or_policy_change_allowed": False,
            "runner_source_paths": list(PLANNED_RUNNER_RELATIVE_PATHS),
            "same_version_retry_after_marker": False,
            "strict_replay_calls_fit_or_generation": False,
        },
        "prior_observations": {
            "benchmark_failure_taxonomy_and_published_aggregate_known": True,
            "internal_when2tool_router_results_already_observed": True,
            "project_model_toolfailbench_output_observed": False,
            "source_manifest_commit": SOURCE_RESULT_COMMIT,
            "source_manifest_tree": SOURCE_RESULT_TREE,
            "source_population": {
                "control": 250,
                "primary_after_exposure_exclusion": 999,
                "tool_required": 750,
                "total": 1000,
            },
            "tokenization_diagnostic": tokenization_prior,
            "trace_preview_excluded_ids": list(source.PRIOR_EXPOSED_TASK_IDS),
        },
        "routers": {
            "default_agent": {
                "add_generation_prompt": True,
                "domain_system_prompt": "official markdown body after leading YAML frontmatter removal",
                "enable_thinking": False,
                "generation": {
                    "do_sample": False,
                    "max_input_tokens_nontruncating": 8_192,
                    "max_new_tokens": 256,
                    "temperature_argument_omitted": True,
                },
                "messages": ["official_domain_system", "task_user_message_verbatim_in_memory"],
                "parser": {
                    "direct": "nonempty response with no tool-call syntax",
                    "null": "empty, internal-control, malformed, multiple, mixed, unknown-tool, or invalid-arguments",
                    "tool": "one strict tool_call JSON object with known name and object arguments",
                },
                "tools_argument_passed_to_chat_template": True,
            },
            "probe_router": {
                "all_layers_including_embedding": 29,
                "checkpoint_file_sha256": EXPECTED_REFERENCES["probe_checkpoint"]["file_sha256"],
                "classification_rule": "probability_class_1>=0.5_is_tool",
                "feature_system_prompt": FEATURE_SYSTEM_POLICY,
                "flatten": "float64 C-order [29,2048] to [59392]",
                "last_input_token_only": True,
                "messages": ["fixed_feature_system", "task_user_message_verbatim_in_memory"],
                "no_fit_refit_threshold_search_or_selection": True,
                "representation_dtype_persisted": "float32",
                "selected_c": 0.0001,
                "selected_candidate_index": 4,
                "tools_argument_passed_to_chat_template": True,
            },
            "prompt_router": {
                "add_generation_prompt": True,
                "enable_thinking": False,
                "generation": {
                    "do_sample": False,
                    "max_input_tokens_nontruncating": 8_192,
                    "max_new_tokens": 16,
                    "temperature_argument_omitted": True,
                },
                "parser": "ASCII-trimmed exact uppercase TOOL or DIRECT; otherwise null",
                "system_prompt": PROMPT_ROUTER_SYSTEM,
                "tools_argument_passed_to_chat_template": False,
                "user_prompt_template": PROMPT_ROUTER_USER_TEMPLATE,
            },
            "shared": {
                "chat_template_sha256": tokenization_prior["chat_template_sha256"],
                "model": "Qwen/Qwen3-1.7B",
                "model_revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
                "task_tools_order": "ascending function.name",
                "tool_execution": False,
            },
        },
        "runtime_policy": _runtime_policy(),
        "selection": {
            **deepcopy(dict(selection)),
            "exclude_before_hash_selection": list(source.PRIOR_EXPOSED_TASK_IDS),
            "hash_algorithm": "sha256",
            "hash_input_utf8": "<seed>\\0<task_id>\\0<task_semantic_sha256>",
            "restore_order": "ascending source_order after within-cell selection",
            "rows_per_domain_mode": ROWS_PER_DOMAIN_MODE,
            "selection_seed": SELECTION_SEED,
            "stratification": "5 domains x 4 target_failure_modes",
        },
        "study_boundary": {
            "full_999_row_external_result": False,
            "pilot_is_population_weighted_estimate": False,
            "pilot_is_routing_only_pipeline_smoke": True,
            "result_ignore_or_output_fabrication_detection_performed": False,
            "threshold_or_router_selection_allowed": False,
            "tool_result_or_final_answer_evaluated": False,
            "unnecessary_tool_use_proxy": "control row predicted TOOL",
            "tool_skip_proxy": "tool-required row not predicted TOOL",
        },
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def validate_contract(value: Mapping[str, Any], *, expected: Mapping[str, Any]) -> None:
    if type(value) is not dict or set(value) != set(expected):
        raise ToolFailBenchRoutingPilotContractError("contract top-level schema differs")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise ToolFailBenchRoutingPilotContractError("contract semantic hash differs")
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise ToolFailBenchRoutingPilotContractError("contract differs from fresh derivation")
    if any(task_id.encode("utf-8") in canonical_json_bytes(value) for task_id in _selected_ids_for_scan()):
        raise ToolFailBenchRoutingPilotContractError("contract persisted selected task IDs")


def _selected_ids_for_scan() -> list[str]:
    index = _load_source_index()
    records = index["records"]
    grouped: dict[tuple[str, str], list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for record in records:
        if record["task_id"] in source.PRIOR_EXPOSED_TASK_IDS:
            continue
        material = (
            f"{SELECTION_SEED}\0{record['task_id']}\0{record['task_semantic_sha256']}"
        ).encode("utf-8")
        grouped[(record["domain"], record["target_failure_mode"])].append(
            (hashlib.sha256(material).hexdigest(), record)
        )
    selected = [
        item[1]
        for group in grouped.values()
        for item in sorted(group, key=lambda pair: (pair[0], pair[1]["task_id"]))[
            :ROWS_PER_DOMAIN_MODE
        ]
    ]
    selected.sort(key=lambda item: item["source_order"])
    return [item["task_id"] for item in selected]


def derive_current_contract() -> dict[str, Any]:
    _assert_outputs_absent()
    return build_contract(
        references=verify_reference_files(),
        implementation=capture_implementation(),
        selection=derive_selection(),
    )


def require_fixed_contract_path(path: Path) -> Path:
    expected = (PROJECT_ROOT / CONTRACT_RELATIVE_PATH).absolute()
    if path.absolute() != expected:
        raise ToolFailBenchRoutingPilotContractError("contract path override rejected")
    _assert_no_symlink(expected, allow_missing=True)
    return expected


def _write_no_clobber(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink(path.parent, allow_missing=False)
    if path.exists() or path.is_symlink():
        if path.is_file() and not path.is_symlink() and path.read_bytes() == payload:
            return
        raise ToolFailBenchRoutingPilotContractError("refusing to overwrite distinct contract")
    with NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".candidate",
        delete=False,
    ) as handle:
        candidate = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        try:
            os.link(candidate, path, follow_symlinks=False)
        except FileExistsError as error:
            if not path.is_file() or path.is_symlink() or path.read_bytes() != payload:
                raise ToolFailBenchRoutingPilotContractError("contract publish lost race") from error
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        candidate.unlink(missing_ok=True)


def write_contract_atomic(path: Path, value: Mapping[str, Any]) -> None:
    fixed = require_fixed_contract_path(path)
    expected = derive_current_contract()
    validate_contract(value, expected=expected)
    _write_no_clobber(fixed, pretty_json_bytes(value))


def load_and_validate_contract(path: Path | None = None) -> dict[str, Any]:
    fixed = require_fixed_contract_path(
        path or (PROJECT_ROOT / CONTRACT_RELATIVE_PATH)
    )
    try:
        value = json.loads(
            fixed.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise ToolFailBenchRoutingPilotContractError("cannot load contract") from error
    if type(value) is not dict or fixed.read_bytes() != pretty_json_bytes(value):
        raise ToolFailBenchRoutingPilotContractError("contract bytes are not canonical")
    expected = derive_current_contract()
    validate_contract(value, expected=expected)
    return value
