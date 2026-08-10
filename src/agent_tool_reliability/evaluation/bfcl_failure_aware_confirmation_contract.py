"""Preregister the model-output-blind BFCL routing confirmation experiment."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
from tempfile import NamedTemporaryFile
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_VERSION = 1
ARTIFACT_NAMESPACE = "phase11_bfcl_failure_aware_confirmation_v1"
SCOPE = "phase11-bfcl-failure-aware-confirmation-v1"
CONTRACT_RELATIVE_PATH = (
    "configs/external_validation/bfcl_failure_aware_confirmation.v1.json"
)
PREDECESSOR_COMMIT = "68e12b7000b2a782fc3db9f12efb0a850add5fbc"
PREDECESSOR_TREE = "92f53209c6f44f62c930a766a66071a8e46be170"
SOURCE_REVISION = "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda"

SOURCE_INDEX_RELATIVE_PATH = (
    "data/processed/bfcl_failure_aware_confirmation_source.v1/index.v1.json"
)
SOURCE_REPORT_RELATIVE_PATH = (
    "data/processed/bfcl_failure_aware_confirmation_source.v1/report.v1.json"
)
SOURCE_MANIFEST_RELATIVE_PATH = (
    "data/manifests/bfcl_failure_aware_confirmation_source.v1.json"
)
RAW_ROOT_RELATIVE_PATH = f"data/raw/bfcl_confirmation/{SOURCE_REVISION}"

MATERIALIZATION_ROOT_RELATIVE_PATH = (
    "experiments/local/phase11/qwen3_1_7b/"
    "bfcl_failure_aware_confirmation_materialization_v1"
)
MATERIALIZATION_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase11_qwen3_1_7b_bfcl_failure_aware_confirmation_materialization.v1.json"
)
EVALUATION_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase11/qwen3_1_7b/"
    ".bfcl_failure_aware_confirmation_evaluation_v1.candidate"
)
EVALUATION_FINAL_RELATIVE_PATH = (
    "experiments/local/phase11/qwen3_1_7b/"
    "bfcl_failure_aware_confirmation_evaluation_v1"
)
EVALUATION_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase11_qwen3_1_7b_bfcl_failure_aware_confirmation.v1.json"
)

AUTHORING_IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_bfcl_failure_aware_confirmation.py",
    "src/agent_tool_reliability/evaluation/"
    "bfcl_failure_aware_confirmation_contract.py",
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/run_bfcl_failure_aware_confirmation.py",
    "src/agent_tool_reliability/agent/bfcl_failure_aware_confirmation.py",
)

EXPECTED_ROWS = 479
EXPECTED_DIRECT = 239
EXPECTED_TOOL = 240
EXPECTED_CATEGORY_COUNTS = {
    "irrelevance": 239,
    "multiple": 60,
    "parallel": 60,
    "parallel_multiple": 60,
    "simple": 60,
}
EXPECTED_TOOL_COUNT_DISTRIBUTION = {"1": 359, "2": 51, "3": 51, "4": 18}
EXPECTED_UNIQUE_TOOL_NAMES = 553
EXPECTED_SCHEMA_TYPE_COUNTS = {
    "any": 2,
    "array": 125,
    "boolean": 77,
    "dict": 704,
    "float": 314,
    "integer": 468,
    "string": 1059,
}
EXPECTED_PROPERTY_NAMED_TYPE_COUNT = 8
EXPECTED_ROW_IDS_SHA256 = (
    "8fd3d42f0b50ac3c804b9e1a8d940fe881638ea2921c3723b4dfcbfc431a9d71"
)
EXPECTED_INDEX_RECORDS_SHA256 = (
    "10fa3ec62abf2352eec60c5b87dd16073304eb5b479fd5e9a91879bea25ee306"
)
EXPECTED_NORMALIZED_TOOLS_ROW_HASHES_SHA256 = (
    "8642b7489ec096c7e23b14170dfc42338857a0f918e5e42c0f6e6737fdcd920a"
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

TOKENIZER_PRIOR = {
    "probe_router": {
        "counts_sha256": "f5706c11832bea02d7d7f884ee963e53081a66846de1326077320edf2feb4ec9",
        "input_ids_row_hashes_sha256": (
            "59c94b3ce43e9ce23664a396974d04b48549f5184750a696d83b7c4220339d30"
        ),
        "maximum": 1010,
        "minimum": 223,
        "sum": 177101,
    },
    "prompt_router": {
        "counts_sha256": "d1d3e4494b62c3b121c7689517ab8dec70ffe2148c25e1c285ac38b388e90133",
        "input_ids_row_hashes_sha256": (
            "4147cc223def5400d48a5d80d053f605617f435fa0cc260d1a31c52bcefd46e2"
        ),
        "maximum": 858,
        "minimum": 191,
        "sum": 148588,
    },
}

SHARDS = (
    {"category": "irrelevance", "row_count": 48, "shard": "irrelevance_00", "start_position": 0},
    {"category": "irrelevance", "row_count": 48, "shard": "irrelevance_01", "start_position": 48},
    {"category": "irrelevance", "row_count": 48, "shard": "irrelevance_02", "start_position": 96},
    {"category": "irrelevance", "row_count": 48, "shard": "irrelevance_03", "start_position": 144},
    {"category": "irrelevance", "row_count": 47, "shard": "irrelevance_04", "start_position": 192},
    {"category": "simple", "row_count": 60, "shard": "simple", "start_position": 239},
    {"category": "multiple", "row_count": 60, "shard": "multiple", "start_position": 299},
    {"category": "parallel", "row_count": 60, "shard": "parallel", "start_position": 359},
    {"category": "parallel_multiple", "row_count": 60, "shard": "parallel_multiple", "start_position": 419},
)

REFERENCE_FILES: Mapping[str, tuple[str, str | None]] = {
    "configs/external_validation/bfcl_failure_aware_confirmation_source.v1.json": (
        "ad99adbd789d9c61d322ea66cddd8317bdc811da01e17d899a6c01e9b47c8d00",
        "e4e9aa251422f23e0754b517271bc5beecb74315e68a6ccbf24798bf369b4308",
    ),
    SOURCE_MANIFEST_RELATIVE_PATH: (
        "d5a2d6bc042e9397e5ac139e86f1e4ae4cbd36981d80d5da7e25c61f4fa64df4",
        "1f710c303caeceb15f9dd516ab8e62fc9a38f1cd6b9abd0a0c164cc31c3ba4d6",
    ),
    SOURCE_INDEX_RELATIVE_PATH: (
        "5f23c7f8e22729be4362b2cfd9c17412204c280b705420d3b28991c13d2f9ff8",
        "d1cb5a6cf2b7f2d121914e2836a35ef4b22d5068075b466fac1d76d1dcfc4ed1",
    ),
    SOURCE_REPORT_RELATIVE_PATH: (
        "a737f67f787e910f34abe7e6a4d3dd1f8099f7033337708428200836f537138e",
        "9c8a6906225aea304b8ec27962f7948549d34a3814513f59dc5be8a5e6f1eedb",
    ),
    f"{RAW_ROOT_RELATIVE_PATH}/BFCL_v3_irrelevance.json": (
        "975f51c51f688649fd190078efd87081241e0a326f9114a2ea3c1ca2440d8690", None,
    ),
    f"{RAW_ROOT_RELATIVE_PATH}/BFCL_v3_multiple.json": (
        "aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a", None,
    ),
    f"{RAW_ROOT_RELATIVE_PATH}/BFCL_v3_parallel.json": (
        "fad375d68295776efb63e5aa331dd884f8635e7bb50e05908113c74f14281c3c", None,
    ),
    f"{RAW_ROOT_RELATIVE_PATH}/BFCL_v3_parallel_multiple.json": (
        "8863ea8433239f55c5f016154cf0830853c89f693c6ea270396a2fa121960579", None,
    ),
    f"{RAW_ROOT_RELATIVE_PATH}/BFCL_v3_simple.json": (
        "fbc37b2ad252bf9af985582e0e07b456173fe627d957491472ea9cef5fb83158", None,
    ),
    "configs/external_validation/toolfailbench_routing_pilot.v1.json": (
        "c789746baa8089d79f6ffb8341ac77cf8b06b84a810eb7e87507772c44de8d76",
        "b1e458bd980f8e3ac2809a0125e364fbe184dacbea605fbd73dcb8483f185fa7",
    ),
    "configs/external_validation/toolfailbench_risk_aware_holdout.v1.json": (
        "686e5846467f4c250e2697a2192f1c1e666dbdca71a49cbd5a145a6a3e839992",
        "fbd83282a997d3729c1d9387ee733fb4f5681021af6236a817cbff1b1795d675",
    ),
    "experiments/manifests/phase9_qwen3_1_7b_toolfailbench_risk_aware_holdout.v1.json": (
        "09eabe15b91bd7d5e67ee28c19a71d785f1044d189925ef701974e254e406c47",
        "d5145fd2b1114d1f99d6cbec339392497ff756dbe2a4a110dd8817bc2140769f",
    ),
    "models/manifests/qwen3_1_7b.v1.json": (
        "6bba6f8df74e18820e777ba52a21ea8bea3a363d9f4aa55d4b5fb0063f828571", None,
    ),
    "models/notices/QWEN3_1_7B.md": (
        "6898bc32a928d5a54d96ebbb906f90a7e9aeccf675403ed1aaf63f17686fd4c6", None,
    ),
    "configs/probes/qwen3_1_7b_single_hop900_linear_probe.v2.json": (
        "dd45f8488c71b9d323717ae6162f5a5c1e7e7b50af41538720b5d51c4025ed20", None,
    ),
    "experiments/manifests/phase1h_qwen3_1_7b_linear_probe.v2.json": (
        "0a39dab65f85bd1e98431a673a4c4ba1b2a9090e5ba22d92a11493e83deec1b7",
        "01895289a1f1d643c28b972213e8291cd1a9d096c5064a4dadf143e9212cf504",
    ),
    "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/report.v2.json": (
        "a15109cb52abdaae5ea35fb1ec9951055284c5f30e46bf35d113dd5d60f764f2",
        "84c5f85179cb3ce23802b9eed43934d3c1594e6a60aa47a2f9d33467451c6771",
    ),
    "experiments/local/phase1h/qwen3_1_7b/linear_probe_v2/checkpoint.v2.safetensors": (
        "9b596fbdaff432b2af0eb8003c475f59956765fb3b659961a41dc6171bf50d9b", None,
    ),
    "pyproject.toml": ("c206f871e27d5969efce362badc5d00cee496bca1da8b15ab2e64abae8558b88", None),
    "uv.lock": ("0f5ce05a5a8ff29e2645d9b1d3277e5366e117e5ee0a82ed4beb9544dd78ad18", None),
    ".python-version": ("db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5", None),
    "environments/probe_v2/pyproject.toml": (
        "0245afb766398c6adf2d084e6f53daef2a51df28d587e29ff4a276d48e9ae15c", None,
    ),
    "environments/probe_v2/uv.lock": (
        "03de3dced4afb3bc5fd618310e55fb603c769040540c0db5909d9fb8dea7beaa", None,
    ),
    "environments/probe_v2/.python-version": (
        "db82937e1f1830581a9553c7814f5c5fcacb6dfdef8310b43e9a812c887acaf5", None,
    ),
    "src/agent_tool_reliability/evaluation/toolfailbench_routing_pilot_contract.py": (
        "d92fb94b72258bb26783d8cc72d3ddd5a3386ea3f49fc6d3932dec04c3d4e591", None,
    ),
    "src/agent_tool_reliability/agent/toolfailbench_routing_pilot.py": (
        "c48197227d128c79f3826fb6e6482259df1abb379b06534dfc8452b32cbc51cc", None,
    ),
    "src/agent_tool_reliability/agent/toolfailbench_risk_aware_holdout.py": (
        "98d08b26982dad77245170c136a000d05d45350c63a276f2454f411a6011465e", None,
    ),
    "src/agent_tool_reliability/evaluation/bfcl_confirmation_source.py": (
        "f5ec7042b1fbce10dd8c530348b240cdb693e7d573065b4fea0f9628fc86b4d4", None,
    ),
    "src/agent_tool_reliability/evaluation/bfcl_confirmation_source_contract.py": (
        "8a042a7616422bad2fd65afb3c0a9fca9d881580d812cd015b8f257efaeea920", None,
    ),
}

_SHA256 = re.compile(r"[0-9a-f]{64}")
_CONTROL_TOKEN = re.compile(r"<\|[^>\r\n]{1,128}\|>")
_FORBIDDEN_KEYS = frozenset(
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


class BFCLFailureAwareConfirmationContractError(RuntimeError):
    """The BFCL population, frozen policy, or preregistration differs."""


def _json_safe(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise BFCLFailureAwareConfirmationContractError(f"non-finite value at {path}")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _json_safe(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise BFCLFailureAwareConfirmationContractError(f"non-string key at {path}")
            _json_safe(item, f"{path}.{key}")
        return
    raise BFCLFailureAwareConfirmationContractError(f"unsupported value at {path}")


def canonical_json_bytes(value: Any) -> bytes:
    _json_safe(value)
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def pretty_json_bytes(value: Mapping[str, Any]) -> bytes:
    _json_safe(value)
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
        + "\n"
    ).encode("utf-8")


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = {key: item for key, item in value.items() if key != "semantic_sha256"}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_relative(relative: str) -> None:
    pure = PurePosixPath(relative)
    if not relative or pure.is_absolute() or ".." in pure.parts or pure.as_posix() != relative:
        raise BFCLFailureAwareConfirmationContractError("relative path differs")


def _assert_no_symlink(path: Path, *, allow_missing: bool) -> None:
    try:
        relative = path.absolute().relative_to(PROJECT_ROOT.absolute())
    except ValueError as error:
        raise BFCLFailureAwareConfirmationContractError("path escapes project root") from error
    cursor = PROJECT_ROOT.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise BFCLFailureAwareConfirmationContractError("path contains symlink")
        elif not allow_missing:
            raise BFCLFailureAwareConfirmationContractError("required path is absent")


def _load_json(path: Path, label: str) -> dict[str, Any]:
    _assert_no_symlink(path, allow_missing=False)
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise BFCLFailureAwareConfirmationContractError(f"cannot read {label}: {error}") from error
    if type(value) is not dict:
        raise BFCLFailureAwareConfirmationContractError(f"{label} must be an object")
    return value


def _file_reference(relative: str) -> dict[str, Any]:
    _require_relative(relative)
    path = PROJECT_ROOT / relative
    _assert_no_symlink(path, allow_missing=False)
    if not path.is_file():
        raise BFCLFailureAwareConfirmationContractError(f"reference is absent: {relative}")
    return {
        "file_sha256": sha256_file(path),
        "relative_path": relative,
        "size_bytes": path.stat().st_size,
    }


def _verify_references() -> dict[str, dict[str, Any]]:
    observed: dict[str, dict[str, Any]] = {}
    for relative, (expected_file, expected_semantic) in REFERENCE_FILES.items():
        reference = _file_reference(relative)
        if reference["file_sha256"] != expected_file:
            raise BFCLFailureAwareConfirmationContractError(
                f"reference hash differs: {relative}"
            )
        if expected_semantic is not None:
            value = _load_json(PROJECT_ROOT / relative, relative)
            if (
                value.get("semantic_sha256") != expected_semantic
                or semantic_sha256(value) != expected_semantic
            ):
                raise BFCLFailureAwareConfirmationContractError(
                    f"reference semantic differs: {relative}"
                )
            reference["semantic_sha256"] = expected_semantic
        observed[relative] = reference
    return observed


def normalize_bfcl_schema(value: Any) -> Any:
    """Normalize only BFCL's documented type vocabulary, preserving source order."""
    if type(value) is dict:
        result: dict[str, Any] = {}
        for key, item in value.items():
            if key == "type" and type(item) is str:
                if item == "any":
                    continue
                result[key] = {"dict": "object", "float": "number"}.get(item, item)
            else:
                result[key] = normalize_bfcl_schema(item)
        return result
    if type(value) is list:
        return [normalize_bfcl_schema(item) for item in value]
    return deepcopy(value)


def normalize_bfcl_tools(value: Any) -> list[dict[str, Any]]:
    if type(value) is not list or not value:
        raise BFCLFailureAwareConfirmationContractError("function inventory differs")
    tools: list[dict[str, Any]] = []
    names: list[str] = []
    for function in value:
        if (
            type(function) is not dict
            or set(function) != {"description", "name", "parameters"}
            or type(function["name"]) is not str
            or not function["name"]
            or type(function["description"]) is not str
            or type(function["parameters"]) is not dict
        ):
            raise BFCLFailureAwareConfirmationContractError("BFCL function schema differs")
        names.append(function["name"])
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": function["name"],
                    "description": function["description"],
                    "parameters": normalize_bfcl_schema(function["parameters"]),
                },
            }
        )
    if len(names) != len(set(names)):
        raise BFCLFailureAwareConfirmationContractError("tool names are duplicated")
    tools.sort(key=lambda item: item["function"]["name"])
    return tools


def _schema_type_counts(value: Any) -> Counter[str]:
    counts: Counter[str] = Counter()

    def visit(node: Any, *, schema_node: bool) -> None:
        if type(node) is dict:
            if schema_node and "type" in node and type(node["type"]) is str:
                counts[node["type"]] += 1
            properties = node.get("properties") if schema_node else None
            for key, child in node.items():
                if key == "properties" and type(properties) is dict:
                    for property_schema in properties.values():
                        visit(property_schema, schema_node=True)
                elif key == "items":
                    visit(child, schema_node=True)
                elif key != "properties":
                    visit(child, schema_node=False)
        elif type(node) is list:
            for child in node:
                visit(child, schema_node=False)

    visit(value, schema_node=True)
    return counts


def derive_population() -> dict[str, Any]:
    index = _load_json(PROJECT_ROOT / SOURCE_INDEX_RELATIVE_PATH, "BFCL selected index")
    records = index.get("records")
    if (
        type(records) is not list
        or len(records) != EXPECTED_ROWS
        or index.get("row_ids_sha256") != EXPECTED_ROW_IDS_SHA256
        or index.get("records_sha256") != EXPECTED_INDEX_RECORDS_SHA256
        or hashlib.sha256(canonical_json_bytes(records)).hexdigest()
        != EXPECTED_INDEX_RECORDS_SHA256
    ):
        raise BFCLFailureAwareConfirmationContractError("BFCL selected index differs")
    wanted: dict[str, dict[int, Mapping[str, Any]]] = defaultdict(dict)
    for record in records:
        if (
            type(record) is not dict
            or set(record)
            != {
                "category", "routing_label", "row_id", "selection_key_sha256",
                "selection_rank", "source_file", "source_order",
            }
            or type(record["source_order"]) is not int
            or type(record["source_file"]) is not str
            or type(record["row_id"]) is not str
        ):
            raise BFCLFailureAwareConfirmationContractError("BFCL index record differs")
        wanted[record["source_file"]][record["source_order"]] = record
    raw_rows: dict[tuple[str, int], dict[str, Any]] = {}
    for source_file, positions in wanted.items():
        relative = f"{RAW_ROOT_RELATIVE_PATH}/{source_file}"
        if relative not in REFERENCE_FILES:
            raise BFCLFailureAwareConfirmationContractError("BFCL source file differs")
        path = PROJECT_ROOT / relative
        with path.open("r", encoding="utf-8") as handle:
            for source_order, line in enumerate(handle):
                if source_order not in positions:
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as error:
                    raise BFCLFailureAwareConfirmationContractError(
                        "BFCL source JSONL differs"
                    ) from error
                if type(value) is not dict:
                    raise BFCLFailureAwareConfirmationContractError("BFCL source row differs")
                raw_rows[(source_file, source_order)] = value
    if len(raw_rows) != EXPECTED_ROWS:
        raise BFCLFailureAwareConfirmationContractError("BFCL selected source rows are incomplete")

    categories: Counter[str] = Counter()
    labels: Counter[str] = Counter()
    tool_counts: Counter[int] = Counter()
    type_counts: Counter[str] = Counter()
    unique_tool_names: set[str] = set()
    property_named_type = 0
    normalized_hashes: list[str] = []
    content_anchors: list[dict[str, Any]] = []
    question_chars: list[int] = []
    tools_chars: list[int] = []
    for position, record in enumerate(records):
        row = raw_rows[(record["source_file"], record["source_order"])]
        if (
            set(row) != {"function", "id", "question"}
            or row["id"] != record["row_id"]
            or type(row["question"]) is not list
            or len(row["question"]) != 1
            or type(row["question"][0]) is not list
            or len(row["question"][0]) != 1
            or type(row["question"][0][0]) is not dict
            or set(row["question"][0][0]) != {"content", "role"}
            or row["question"][0][0]["role"] != "user"
            or type(row["question"][0][0]["content"]) is not str
            or not row["question"][0][0]["content"]
        ):
            raise BFCLFailureAwareConfirmationContractError("BFCL question schema differs")
        question = row["question"][0][0]["content"]
        tools = normalize_bfcl_tools(row["function"])
        if _CONTROL_TOKEN.search(question) or _CONTROL_TOKEN.search(
            canonical_json_bytes(tools).decode("utf-8")
        ):
            raise BFCLFailureAwareConfirmationContractError("reserved control token in BFCL input")
        categories[record["category"]] += 1
        labels[record["routing_label"]] += 1
        tool_counts[len(tools)] += 1
        unique_tool_names.update(item["function"]["name"] for item in tools)
        for function in row["function"]:
            type_counts.update(_schema_type_counts(function["parameters"]))
            properties = function["parameters"].get("properties")
            if type(properties) is dict and type(properties.get("type")) is dict:
                property_named_type += 1
        tools_hash = hashlib.sha256(canonical_json_bytes(tools)).hexdigest()
        normalized_hashes.append(tools_hash)
        question_chars.append(len(question))
        tools_chars.append(len(canonical_json_bytes(tools).decode("utf-8")))
        content_anchors.append(
            {
                "index_record_sha256": hashlib.sha256(
                    canonical_json_bytes(record)
                ).hexdigest(),
                "position": position,
                "question_sha256": hashlib.sha256(question.encode("utf-8")).hexdigest(),
                "raw_row_semantic_sha256": hashlib.sha256(canonical_json_bytes(row)).hexdigest(),
                "tools_sha256": tools_hash,
            }
        )
    observed_tool_counts = {str(key): value for key, value in sorted(tool_counts.items())}
    observed_types = dict(sorted(type_counts.items()))
    normalized_aggregate = hashlib.sha256(canonical_json_bytes(normalized_hashes)).hexdigest()
    if (
        dict(sorted(categories.items())) != EXPECTED_CATEGORY_COUNTS
        or dict(sorted(labels.items())) != {"direct": EXPECTED_DIRECT, "tool": EXPECTED_TOOL}
        or observed_tool_counts != EXPECTED_TOOL_COUNT_DISTRIBUTION
        or len(unique_tool_names) != EXPECTED_UNIQUE_TOOL_NAMES
        or observed_types != EXPECTED_SCHEMA_TYPE_COUNTS
        or property_named_type != EXPECTED_PROPERTY_NAMED_TYPE_COUNT
        or normalized_aggregate != EXPECTED_NORMALIZED_TOOLS_ROW_HASHES_SHA256
    ):
        raise BFCLFailureAwareConfirmationContractError("BFCL structural prior differs")
    return {
        "adapter_content_anchor_sha256": hashlib.sha256(
            canonical_json_bytes(content_anchors)
        ).hexdigest(),
        "category_counts": dict(sorted(categories.items())),
        "direct_rows": EXPECTED_DIRECT,
        "index_records_sha256": EXPECTED_INDEX_RECORDS_SHA256,
        "normalized_tools_row_hashes_sha256": normalized_aggregate,
        "property_named_type_schema_count": property_named_type,
        "question_character_summary": {
            "maximum": max(question_chars), "minimum": min(question_chars), "sum": sum(question_chars)
        },
        "row_ids_persisted": False,
        "row_ids_sha256": EXPECTED_ROW_IDS_SHA256,
        "rows": EXPECTED_ROWS,
        "schema_type_counts_before_normalization": observed_types,
        "tool_count_distribution": observed_tool_counts,
        "tool_rows": EXPECTED_TOOL,
        "tools_character_summary_after_normalization": {
            "maximum": max(tools_chars), "minimum": min(tools_chars), "sum": sum(tools_chars)
        },
        "unique_tool_names": len(unique_tool_names),
    }


def _scan_raw_free(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise BFCLFailureAwareConfirmationContractError(f"non-finite contract value at {path}")
        return
    if type(value) is list:
        if len(value) >= EXPECTED_ROWS:
            raise BFCLFailureAwareConfirmationContractError("row-scale contract array forbidden")
        for index, item in enumerate(value):
            _scan_raw_free(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str or key in _FORBIDDEN_KEYS:
                raise BFCLFailureAwareConfirmationContractError(f"raw key in contract: {path}.{key}")
            _scan_raw_free(item, f"{path}.{key}")
        return
    raise BFCLFailureAwareConfirmationContractError(f"unsupported contract value at {path}")


def _assert_future_state_absent(
    *, require_runner_absent: bool, require_outputs_absent: bool
) -> None:
    if require_runner_absent:
        for relative in PLANNED_RUNNER_RELATIVE_PATHS:
            path = PROJECT_ROOT / relative
            _assert_no_symlink(path, allow_missing=True)
            if path.exists() or path.is_symlink():
                raise BFCLFailureAwareConfirmationContractError("future runner already exists")
    if require_outputs_absent:
        materialization = PROJECT_ROOT / MATERIALIZATION_ROOT_RELATIVE_PATH
        for path in (
            materialization,
            PROJECT_ROOT / MATERIALIZATION_EVIDENCE_RELATIVE_PATH,
            PROJECT_ROOT / EVALUATION_CANDIDATE_RELATIVE_PATH,
            PROJECT_ROOT / EVALUATION_FINAL_RELATIVE_PATH,
            PROJECT_ROOT / EVALUATION_EVIDENCE_RELATIVE_PATH,
        ):
            _assert_no_symlink(path, allow_missing=True)
            if path.exists() or path.is_symlink():
                raise BFCLFailureAwareConfirmationContractError("future output already exists")
        if materialization.parent.exists() and tuple(
            materialization.parent.glob(f".{materialization.name}*")
        ):
            raise BFCLFailureAwareConfirmationContractError("future output orphan exists")


def _implementation_references() -> dict[str, dict[str, Any]]:
    return {
        relative: _file_reference(relative)
        for relative in AUTHORING_IMPLEMENTATION_RELATIVE_PATHS
    }


def build_contract(
    *, require_runner_absent: bool = True, require_outputs_absent: bool = True
) -> dict[str, Any]:
    _assert_future_state_absent(
        require_runner_absent=require_runner_absent,
        require_outputs_absent=require_outputs_absent,
    )
    references = _verify_references()
    population = derive_population()
    prior = _load_json(
        PROJECT_ROOT
        / "experiments/manifests/phase9_qwen3_1_7b_toolfailbench_risk_aware_holdout.v1.json",
        "ToolFailBench risk-aware result",
    )
    prior_metrics = prior["metrics"]["overall"]
    implementation = _implementation_references()
    value: dict[str, Any] = {
        "adapter": {
            "function_key_order": ["name", "description", "parameters"],
            "schema_key_order": "preserve_source_order",
            "tool_list_order": "function_name_ascending_unicode_codepoint",
            "type_mapping": {"any": "omit_type", "dict": "object", "float": "number"},
            "wrapper": "openai_function",
            "wrapper_key_order": ["type", "function"],
        },
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "boundaries": {
            "bfcl_model_outputs_or_metrics_observed_before_contract": False,
            "bfcl_answer_correctness_claim_allowed": False,
            "fit_partial_fit_or_refit_allowed": False,
            "official_tool_execution_allowed": False,
            "router_or_threshold_selection_on_bfcl_allowed": False,
            "source_body_and_structure_observed_before_contract": True,
            "tokenizer_only_adapter_diagnostic_observed_before_contract": True,
        },
        "contract_version": CONTRACT_VERSION,
        "implementation": {
            "authoring_files": implementation,
            "authoring_files_sha256": hashlib.sha256(
                canonical_json_bytes(implementation)
            ).hexdigest(),
            "planned_runner_files": list(PLANNED_RUNNER_RELATIVE_PATHS),
        },
        "inputs": references,
        "materialization": {
            "feature_extraction": "last_input_token_all_29_layers_float32",
            "manifest": MATERIALIZATION_EVIDENCE_RELATIVE_PATH,
            "prompt_generation": "fixed_prompt_router_only_max_new_tokens_16",
            "root": MATERIALIZATION_ROOT_RELATIVE_PATH,
            "shard_count": len(SHARDS),
            "shards": [dict(item) for item in SHARDS],
            "stage_commit_required_before_evaluation": True,
        },
        "metrics": {
            "assigned_denominator_includes_null_as_incorrect": True,
            "category_and_routing_label_subgroups": True,
            "descriptive_router_metrics": [
                "overall_route_accuracy", "balanced_route_accuracy",
                "tool_required_recall", "direct_required_direct_rate",
                "valid", "null",
            ],
            "null_confusion_policy": (
                "direct_required_null_is_false_positive_and_"
                "tool_required_null_is_false_negative"
            ),
            "pairwise_same_row_correctness": True,
            "primary_risk_cost": "(4*false_negative + false_positive)/assigned",
            "q12_rounding": "decimal_round_half_even",
            "routers": ["probe_router", "prompt_router", "risk_aware_router"],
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
        "population": population,
        "predecessor": {"commit": PREDECESSOR_COMMIT, "tree": PREDECESSOR_TREE},
        "prior_observations": {
            "bfcl_model_output_or_metric_observed": False,
            "design_is_failure_informed_by_toolfailbench": True,
            "source_structure_and_adapter_token_lengths_observed": True,
            "toolfailbench_959_result": {
                "probe_router": {
                    key: prior_metrics["probe_router"][key]
                    for key in (
                        "assigned", "overall_route_accuracy_q12",
                        "risk_cost_numerator", "risk_cost_per_assigned_q12",
                    )
                },
                "risk_aware_router": {
                    key: prior_metrics["risk_aware_router"][key]
                    for key in (
                        "assigned", "overall_route_accuracy_q12",
                        "risk_cost_numerator", "risk_cost_per_assigned_q12",
                    )
                },
                "risk_aware_underperformed_probe_on_toolfailbench": True,
            },
        },
        "representation": {
            "feature_flatten": "float64_C_order_layer_then_hidden_29x2048_to_59392",
            "feature_system_policy": FEATURE_SYSTEM_POLICY,
            "input_truncation_allowed": False,
            "maximum_input_tokens": 8192,
            "prompt_router_system_policy": PROMPT_ROUTER_SYSTEM,
            "prompt_router_user_template": PROMPT_ROUTER_USER_TEMPLATE,
            "tokenizer_prior": TOKENIZER_PRIOR,
        },
        "risk_policy": {
            "false_negative_cost": 4,
            "false_positive_cost": 1,
            "high_threshold_inclusive": 0.8,
            "low_threshold_inclusive": 0.2,
            "probability_at_or_above_high": "tool",
            "probability_at_or_below_low": "direct",
            "prompt_null_in_open_interval": "tool_fail_safe",
            "secondary_check_in_open_interval": "fixed_prompt_router",
        },
        "routers": {
            "probe_c": 0.0001,
            "probe_candidate_index": 4,
            "probe_positive_class": 1,
            "probe_threshold_inclusive": 0.5,
            "prompt_parser": "ASCII_trim_then_exact_TOOL_or_DIRECT_else_null",
            "threshold_or_policy_search_on_bfcl": False,
        },
        "runtime_policy": {
            "common": {
                "architecture": "arm64", "machine": "Apple M4 Max",
                "operating_system": "Darwin", "python": "3.11.15",
                "required_environment": {
                    "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                    "PYTHONHASHSEED": "17", "VECLIB_MAXIMUM_THREADS": "1",
                },
            },
            "evaluation": {
                "blas": "Apple Accelerate",
                "packages": {
                    "numpy": "2.3.1", "safetensors": "0.5.3",
                    "scikit-learn": "1.9.0", "scipy": "1.17.1",
                },
                "threadpool_limit": 1,
            },
            "materialization": {
                "attention_implementation": "eager", "device": "mps",
                "dtype": "float16", "fallback_allowed": False,
                "packages": {
                    "numpy": "2.2.6", "safetensors": "0.5.3",
                    "torch": "2.6.0", "transformers": "4.55.2",
                },
            },
        },
        "scope": SCOPE,
        "stage_order": [
            "contract_commit", "runner_commit", "nine_shard_materialization",
            "materialization_evidence_commit", "one_shot_no_fit_evaluation",
            "raw_free_result_commit", "deterministic_report",
        ],
        "status": "preregistered_before_bfcl_model_output",
    }
    value["semantic_sha256"] = semantic_sha256(value)
    _scan_raw_free(value)
    return value


def validate_contract(value: Mapping[str, Any], *, expected: Mapping[str, Any]) -> None:
    if type(value) is not dict or set(value) != set(expected):
        raise BFCLFailureAwareConfirmationContractError("contract schema differs")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise BFCLFailureAwareConfirmationContractError("contract semantic differs")
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise BFCLFailureAwareConfirmationContractError("contract differs from fresh derivation")
    _scan_raw_free(value)
    serialized = canonical_json_bytes(value)
    index = _load_json(PROJECT_ROOT / SOURCE_INDEX_RELATIVE_PATH, "BFCL selected index")
    for record in index["records"]:
        if canonical_json_bytes(record["row_id"]) in serialized:
            raise BFCLFailureAwareConfirmationContractError("contract persisted BFCL row ID")


def _write_no_clobber(path: Path, payload: bytes) -> None:
    expected = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    if path != expected:
        raise BFCLFailureAwareConfirmationContractError("contract path differs")
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink(path.parent, allow_missing=False)
    if path.exists() or path.is_symlink():
        if path.is_file() and not path.is_symlink() and path.read_bytes() == payload:
            return
        raise BFCLFailureAwareConfirmationContractError("distinct contract exists")
    temporary: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.",
            suffix=".candidate", delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, path, follow_symlinks=False)
        except FileExistsError as error:
            raise BFCLFailureAwareConfirmationContractError("contract publish lost race") from error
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
    _write_no_clobber(PROJECT_ROOT / CONTRACT_RELATIVE_PATH, pretty_json_bytes(value))
    return verify_contract_file()


def verify_contract_file() -> dict[str, Any]:
    path = PROJECT_ROOT / CONTRACT_RELATIVE_PATH
    value = _load_json(path, "BFCL confirmation contract")
    expected = build_contract(require_runner_absent=False, require_outputs_absent=False)
    validate_contract(value, expected=expected)
    if path.read_bytes() != pretty_json_bytes(value):
        raise BFCLFailureAwareConfirmationContractError("contract encoding differs")
    return {
        "contract_file_sha256": sha256_file(path),
        "contract_semantic_sha256": value["semantic_sha256"],
        "direct_rows": EXPECTED_DIRECT,
        "row_count": EXPECTED_ROWS,
        "tool_rows": EXPECTED_TOOL,
    }
