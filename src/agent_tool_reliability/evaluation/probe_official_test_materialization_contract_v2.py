"""Preregister official-test label/feature materialization from source index v2.

This module is deliberately standard-library-only at import time.  Contract
authoring reads the already materialized source index to derive a raw-free,
deterministic preflight and shard plan.  It never imports the Qwen runtime,
loads a model/tokenizer, generates a label or feature, predicts, or computes a
metric.
"""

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
import subprocess
from tempfile import NamedTemporaryFile
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_NAMESPACE = "project_independent_official_test_materialization_v2"
CONTRACT_VERSION = 2
CONTRACT_SCOPE = "phase1h-official-test-materialization-contract-v2"
CONTRACT_RELATIVE_PATH = (
    "configs/probes/"
    "qwen3_1_7b_single_hop_official_test_materialization.v2.json"
)

SOURCE_INDEX_RESULT_COMMIT = "1849eedeb77d0f272b99dc6e9e3e5480569e1db2"
SOURCE_INDEX_RESULT_TREE = "a02e660f0b7dcf1596727cffa82722baccd68dbf"

IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/prepare_probe_official_test_materialization_v2.py",
    (
        "src/agent_tool_reliability/evaluation/"
        "probe_official_test_materialization_contract_v2.py"
    ),
)
TEST_RELATIVE_PATH = "tests/unit/test_probe_official_test_materialization_contract_v2.py"
# Documentation authored in the same logical preregistration stage is allowed.
TRACKED_AUTHORING_DOCUMENTATION_PATHS = (
    "README.md",
    "configs/probes/README.md",
    "scripts/README.md",
)
PLANNED_RUNNER_RELATIVE_PATHS = (
    "scripts/materialize_probe_official_test_v2.py",
    (
        "src/agent_tool_reliability/evaluation/"
        "probe_official_test_materialization_v2.py"
    ),
)

LOCAL_ROOT_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/official_test_materialization_v2"
)
PREFLIGHT_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    ".official_test_materialization_v2.preflight.candidate"
)
LABEL_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    ".official_test_materialization_v2.labels.candidate"
)
FEATURE_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    ".official_test_materialization_v2.features.candidate"
)
READINESS_CANDIDATE_RELATIVE_PATH = (
    "experiments/local/phase1h/qwen3_1_7b/"
    ".official_test_materialization_v2.readiness.candidate"
)
PREFLIGHT_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase1h_qwen3_1_7b_official_test_materialization_preflight.v2.json"
)
LABEL_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase1h_qwen3_1_7b_official_test_materialization_labels.v2.json"
)
FEATURE_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase1h_qwen3_1_7b_official_test_materialization_features.v2.json"
)
READINESS_EVIDENCE_RELATIVE_PATH = (
    "experiments/manifests/"
    "phase1h_qwen3_1_7b_official_test_materialization_readiness.v2.json"
)
OUTPUT_RELATIVE_PATHS = (
    LOCAL_ROOT_RELATIVE_PATH,
    PREFLIGHT_CANDIDATE_RELATIVE_PATH,
    LABEL_CANDIDATE_RELATIVE_PATH,
    FEATURE_CANDIDATE_RELATIVE_PATH,
    READINESS_CANDIDATE_RELATIVE_PATH,
    PREFLIGHT_EVIDENCE_RELATIVE_PATH,
    LABEL_EVIDENCE_RELATIVE_PATH,
    FEATURE_EVIDENCE_RELATIVE_PATH,
    READINESS_EVIDENCE_RELATIVE_PATH,
)

EXPECTED_REFERENCES: Mapping[str, Mapping[str, Any]] = {
    "official_evaluation_contract": {
        "relative_path": "configs/probes/qwen3_1_7b_single_hop_official_test_evaluation.v1.json",
        "file_sha256": "074a5d6b3c2182fd734d7c4d04b4a770165d0d41d4540b72a2c9b65d0414354b",
        "size_bytes": 17_424,
    },
    "train_materialization_contract": {
        "relative_path": "configs/materialization/qwen3_1_7b_single_hop900.v1.json",
        "file_sha256": "83065735df90237d968cebb837b1e6ca93fc78ab6087a2bb10bba8834b4a2af4",
        "size_bytes": 29_996,
    },
    "source_index_evidence": {
        "relative_path": "data/manifests/when2tool_single_hop_official_test_source.v2.json",
        "file_sha256": "56f778e7471b6b3a436aab17e3d616c94d6b784f5c1096b730ef9453da5de039",
        "semantic_sha256": "769f8f55ebeac6001a4e62bd544e19f6df396674e615f3b910be058139b16c7c",
        "size_bytes": 7_409,
    },
    "source_index_report": {
        "relative_path": "data/processed/when2tool_single_hop_official_test_source.v2/report.v2.json",
        "file_sha256": "10ca85441fe00faeb21cb85dd7575d31a82679021a44cc9801636f7424aa4f95",
        "semantic_sha256": "c2510097ce1347da4a43a5a2720bf425be1a93094dbc9cff13913e5695789a85",
        "size_bytes": 7_224,
    },
    "source_index": {
        "relative_path": "data/processed/when2tool_single_hop_official_test_source.v2/index.v2.json",
        "file_sha256": "47ffb173642275245e8743c4fa68e0b54566864ef668c756a4741e9e5e4e49d6",
        "semantic_sha256": "8d475b33e750189d289c5dc30b92a92fdc45d49e0debc327591086d2a8419bb1",
        "size_bytes": 11_848_928,
    },
    "source_v1_attempt_marker": {
        "relative_path": "data/processed/.when2tool_single_hop_official_test_source.v1.candidate/attempt.v1.json",
        "file_sha256": "4b9062de209210535de28ad5b3161028c01bc1bd316d9f613203795862f5ccfb",
        "size_bytes": 1_565,
    },
    "source_v1_failure_evidence": {
        "relative_path": "experiments/manifests/phase1h_qwen3_1_7b_official_test_source_attempt1_failure.v1.json",
        "file_sha256": "3aaf9068f648daa11478a742e76e13bb8ce93b72699a0623bb000e6219438f0b",
        "semantic_sha256": "f45be6e912a126686c34b3f6fdcb9fe1cac869b65634e9436161d07833342150",
        "size_bytes": 4_150,
    },
    "model_manifest": {
        "relative_path": "models/manifests/qwen3_1_7b.v1.json",
        "file_sha256": "6bba6f8df74e18820e777ba52a21ea8bea3a363d9f4aa55d4b5fb0063f828571",
        "size_bytes": 7_401,
    },
    "root_project": {
        "relative_path": "pyproject.toml",
        "file_sha256": "c206f871e27d5969efce362badc5d00cee496bca1da8b15ab2e64abae8558b88",
        "size_bytes": 674,
    },
    "root_lock": {
        "relative_path": "uv.lock",
        "file_sha256": "0f5ce05a5a8ff29e2645d9b1d3277e5366e117e5ee0a82ed4beb9544dd78ad18",
        "size_bytes": 59_475,
    },
    "qwen_materialization_source": {
        "relative_path": "src/agent_tool_reliability/models/qwen3_probe_materialization.py",
        "file_sha256": "d944201d5604b3be16f5da61556f389be4345d5b0d6006e32449479f3f905cb0",
        "size_bytes": 45_387,
    },
    "materialization_protocol_source": {
        "relative_path": "src/agent_tool_reliability/evaluation/probe_materialization_protocol.py",
        "file_sha256": "d0818bf29bd0bc94e30b4f3ee608740cf5e5f728155e69df6bcde854f7bdd98d",
        "size_bytes": 49_911,
    },
    "dataset_source": {
        "relative_path": "src/agent_tool_reliability/datasets/when2tool.py",
        "file_sha256": "8f4443205546b9c78d212b345b761e4247c180482184d2bce48ad4e1d34cd3b8",
        "size_bytes": 12_016,
    },
}

EXPECTED_ROW_COUNT = 2_250
EXPECTED_ENVIRONMENTS = (
    "CalculatorEnv", "CodeExecutorEnv", "CountingEnv", "DateTimeEnv",
    "DecodingEnv", "GameRuleEnv", "HashEnv", "HistoricalYearEnv",
    "ListManipulationEnv", "MatrixEnv", "PrimeEnv", "RegexMatchEnv",
    "RetrieverEnv", "ScheduleEnv", "StatisticsEnv",
)
EXPECTED_DIFFICULTIES = ("easy", "hard", "medium")
EXPECTED_DIFFICULTY_COUNTS = {"easy": 750, "hard": 750, "medium": 750}
EXPECTED_TASK_ID_ORDER_SHA256 = "93a7a0fc8326d7c6139d0077266eda8f1bfe7ea91f1db240a37f93c306b9faf6"
EXPECTED_SOURCE_ROW_ORDER_SHA256 = "bb81141708580f268681b58cbdfc95a57f28d625f49888bfc93928dca1f4cc33"
EXPECTED_GROUP_INVENTORY_SHA256 = "548310124585100bc17768796740efb3d5682ab345a9b5066a36906f872d0e80"
EXPECTED_GROUP_COUNT = 45
EXPECTED_SHARD_COUNT = 135
ROWS_PER_SHARD = 20

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_SHA1_RE = re.compile(r"[0-9a-f]{40}")
_SAFE_SHARD_RE = re.compile(r"[A-Za-z0-9_]+")
_FORBIDDEN_IMPORT_ROOTS = frozenset(
    {"datasets", "huggingface_hub", "numpy", "pandas", "pyarrow", "safetensors", "sklearn", "torch", "transformers"}
)
_RAW_CONTRACT_KEYS = frozenset(
    {"answer", "answers", "instruction", "instructions", "parameters", "prompt", "prompts", "row", "rows", "steps", "tools", "predictions", "probabilities", "logits", "hidden_values"}
)


class OfficialTestMaterializationContractError(RuntimeError):
    """The fixed official-test materialization preregistration is invalid."""


def _assert_json_safe(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise OfficialTestMaterializationContractError(f"non-finite float at {path}")
        return
    if type(value) is list:
        for index, item in enumerate(value):
            _assert_json_safe(item, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise OfficialTestMaterializationContractError(f"non-string key at {path}")
            _assert_json_safe(item, f"{path}.{key}")
        return
    raise OfficialTestMaterializationContractError(f"unsupported JSON type at {path}")


def canonical_json_bytes(value: Any) -> bytes:
    _assert_json_safe(value)
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json_bytes({key: item for key, item in value.items() if key != "semantic_sha256"}))


def _strict_json_bytes(payload: bytes, label: str) -> dict[str, Any]:
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, item in pairs:
            if key in result:
                raise ValueError(f"duplicate key {key}")
            result[key] = item
        return result

    try:
        value = json.loads(
            payload,
            object_pairs_hook=reject_duplicates,
            parse_constant=lambda raw: (_ for _ in ()).throw(ValueError(f"non-finite {raw}")),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as error:
        raise OfficialTestMaterializationContractError(f"invalid JSON in {label}") from error
    if type(value) is not dict:
        raise OfficialTestMaterializationContractError(f"{label} must be an object")
    _assert_json_safe(value)
    return value


def _assert_no_symlink_components(root: Path, path: Path, label: str) -> None:
    root = root.absolute()
    path = path.absolute()
    try:
        relative = path.relative_to(root)
    except ValueError as error:
        raise OfficialTestMaterializationContractError(f"{label} escapes project root") from error
    current = root
    if stat.S_ISLNK(os.lstat(current).st_mode):
        raise OfficialTestMaterializationContractError("project root is a symlink")
    for part in relative.parts:
        current = current / part
        try:
            observed = os.lstat(current)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(observed.st_mode):
            raise OfficialTestMaterializationContractError(f"{label} contains a symlink")


def _read_regular(project_root: Path, relative_path: str, label: str) -> bytes:
    pure = PurePosixPath(relative_path)
    if pure.is_absolute() or ".." in pure.parts or str(pure) != relative_path:
        raise OfficialTestMaterializationContractError(f"unsafe {label} path")
    path = project_root / relative_path
    _assert_no_symlink_components(project_root, path, label)
    try:
        observed = os.lstat(path)
    except FileNotFoundError as error:
        raise OfficialTestMaterializationContractError(f"missing {label}") from error
    if not stat.S_ISREG(observed.st_mode):
        raise OfficialTestMaterializationContractError(f"{label} is not a regular file")
    return path.read_bytes()


def _reference(project_root: Path, name: str, expected: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    payload = _read_regular(project_root, expected["relative_path"], name)
    if len(payload) != expected["size_bytes"] or sha256_bytes(payload) != expected["file_sha256"]:
        raise OfficialTestMaterializationContractError(f"{name} bytes drifted")
    value: dict[str, Any] | None = None
    result = {"relative_path": expected["relative_path"], "file_sha256": expected["file_sha256"], "size_bytes": expected["size_bytes"]}
    if "semantic_sha256" in expected:
        value = _strict_json_bytes(payload, name)
        if value.get("semantic_sha256") != expected["semantic_sha256"] or semantic_sha256(value) != expected["semantic_sha256"]:
            raise OfficialTestMaterializationContractError(f"{name} semantic hash drifted")
        result["semantic_sha256"] = expected["semantic_sha256"]
    return result, value


def _git(project_root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=project_root, check=False, capture_output=True, text=True,
    )
    if result.returncode != 0:
        raise OfficialTestMaterializationContractError(f"git {' '.join(args)} failed")
    return result.stdout.strip()


def assert_authoring_git_boundary(project_root: Path = PROJECT_ROOT) -> None:
    root = project_root.absolute()
    if _git(root, "rev-parse", "HEAD") != SOURCE_INDEX_RESULT_COMMIT or _git(root, "rev-parse", "HEAD^{tree}") != SOURCE_INDEX_RESULT_TREE:
        raise OfficialTestMaterializationContractError("authoring HEAD is not the source-index result commit")
    tracked_changes = set(filter(None, _git(root, "diff", "--name-only").splitlines()))
    if not tracked_changes <= set(TRACKED_AUTHORING_DOCUMENTATION_PATHS):
        raise OfficialTestMaterializationContractError(
            "only fixed stage documentation may be tracked-dirty during authoring"
        )
    if _git(root, "diff", "--cached", "--name-only"):
        raise OfficialTestMaterializationContractError("index must be clean before authoring")
    allowed = set(IMPLEMENTATION_RELATIVE_PATHS) | {TEST_RELATIVE_PATH, CONTRACT_RELATIVE_PATH}
    untracked = set(
        filter(None, _git(root, "ls-files", "--others", "--exclude-standard").splitlines())
    )
    if not untracked <= allowed:
        raise OfficialTestMaterializationContractError(
            "unexpected authoring untracked entry: "
            + ", ".join(sorted(untracked - allowed))
        )
    for relative in PLANNED_RUNNER_RELATIVE_PATHS + OUTPUT_RELATIVE_PATHS:
        path = root / relative
        if path.exists() or path.is_symlink():
            raise OfficialTestMaterializationContractError(f"future path must be absent during preregistration: {relative}")


def forbidden_author_imports_loaded() -> tuple[str, ...]:
    import sys
    return tuple(sorted(name for name in _FORBIDDEN_IMPORT_ROOTS if name in sys.modules))


def _validate_source_index(index: Mapping[str, Any]) -> tuple[list[dict[str, Any]], Mapping[str, Any]]:
    if set(index) != {"artifact_namespace", "index_version", "rows", "scope", "semantic_sha256", "source", "summary"}:
        raise OfficialTestMaterializationContractError("source index top-level schema differs")
    if index["semantic_sha256"] != semantic_sha256(index):
        raise OfficialTestMaterializationContractError("source index semantic hash differs")
    rows = index["rows"]
    if type(rows) is not list or len(rows) != EXPECTED_ROW_COUNT:
        raise OfficialTestMaterializationContractError("source index row count differs")
    summary = index["summary"]
    if type(summary) is not dict:
        raise OfficialTestMaterializationContractError("source index summary differs")
    for key, expected in (
        ("task_id_order_sha256", EXPECTED_TASK_ID_ORDER_SHA256),
        ("source_row_order_sha256", EXPECTED_SOURCE_ROW_ORDER_SHA256),
        ("group_inventory_sha256", EXPECTED_GROUP_INVENTORY_SHA256),
    ):
        if summary.get(key) != expected:
            raise OfficialTestMaterializationContractError(f"source index {key} differs")
    normalized: list[dict[str, Any]] = []
    ids: set[int] = set()
    environment_counts: Counter[str] = Counter()
    difficulty_counts: Counter[str] = Counter()
    group_counts: Counter[tuple[str, str, str]] = Counter()
    expected_task_keys = {"answer", "difficulty", "env_name", "id", "instruction", "multi_step", "parameters", "steps", "tags", "tools"}
    for position, raw in enumerate(rows):
        if type(raw) is not dict or set(raw) != {"category", "source_position", "source_semantic_sha256", "task"}:
            raise OfficialTestMaterializationContractError("source index row schema differs")
        task = raw["task"]
        if type(task) is not dict or set(task) != expected_task_keys:
            raise OfficialTestMaterializationContractError("source task schema differs")
        task_id = task["id"]
        environment = task["env_name"]
        difficulty = task["difficulty"]
        category = raw["category"]
        if (
            type(task_id) is not int or task_id in ids
            or type(environment) is not str or environment not in EXPECTED_ENVIRONMENTS
            or type(difficulty) is not str or difficulty not in EXPECTED_DIFFICULTIES
            or type(category) is not str
            or type(task["multi_step"]) is not bool or task["multi_step"] is not False
            or type(task["instruction"]) is not str or not task["instruction"]
            or type(task["answer"]) is not str or not task["answer"]
            or type(task["tools"]) is not list or not all(type(item) is str for item in task["tools"])
            or type(task["parameters"]) is not dict
            or type(task["steps"]) is not list
            or type(task["tags"]) is not list or not all(type(item) is str for item in task["tags"])
            or type(raw["source_position"]) is not int or raw["source_position"] != position
            or type(raw["source_semantic_sha256"]) is not str
            or not _SHA256_RE.fullmatch(raw["source_semantic_sha256"])
            or sha256_bytes(canonical_json_bytes(task)) != raw["source_semantic_sha256"]
        ):
            raise OfficialTestMaterializationContractError("source task binding differs")
        ids.add(task_id)
        environment_counts[environment] += 1
        difficulty_counts[difficulty] += 1
        group_counts[(category, environment, difficulty)] += 1
        normalized.append({
            "category": category,
            "difficulty": difficulty,
            "environment": environment,
            "source_position": position,
            "source_semantic_sha256": raw["source_semantic_sha256"],
            "task_id": task_id,
        })
    if dict(environment_counts) != {environment: 150 for environment in EXPECTED_ENVIRONMENTS}:
        raise OfficialTestMaterializationContractError("source environment counts differ")
    if dict(difficulty_counts) != EXPECTED_DIFFICULTY_COUNTS:
        raise OfficialTestMaterializationContractError("source difficulty counts differ")
    if len(group_counts) != EXPECTED_GROUP_COUNT or set(group_counts.values()) != {50}:
        raise OfficialTestMaterializationContractError("source group counts differ")
    if sha256_bytes(canonical_json_bytes([row["task_id"] for row in normalized])) != EXPECTED_TASK_ID_ORDER_SHA256:
        raise OfficialTestMaterializationContractError("source task order digest differs")
    return normalized, summary


def _derive_plan(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    first_by_environment: dict[str, Mapping[str, Any]] = {}
    grouped: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        first_by_environment.setdefault(row["environment"], row)
        grouped[(row["category"], row["environment"], row["difficulty"])].append(row)
    preflight = [deepcopy(dict(first_by_environment[environment])) for environment in sorted(EXPECTED_ENVIRONMENTS)]
    shards: list[dict[str, Any]] = []
    for category, environment, difficulty in sorted(grouped):
        group_rows = grouped[(category, environment, difficulty)]
        for ordinal, start in enumerate(range(0, len(group_rows), ROWS_PER_SHARD), start=1):
            chunk = group_rows[start : start + ROWS_PER_SHARD]
            shard_id = f"{category}__{environment}__{difficulty}__{ordinal:02d}"
            if not _SAFE_SHARD_RE.fullmatch(shard_id):
                raise OfficialTestMaterializationContractError("unsafe derived shard id")
            shards.append({
                "category": category,
                "difficulty": difficulty,
                "environment": environment,
                "row_count": len(chunk),
                "rows_sha256": sha256_bytes(canonical_json_bytes(list(chunk))),
                "shard_id": shard_id,
                "shard_ordinal": ordinal,
                "source_positions_sha256": sha256_bytes(canonical_json_bytes([row["source_position"] for row in chunk])),
                "source_semantic_hashes_sha256": sha256_bytes(canonical_json_bytes([row["source_semantic_sha256"] for row in chunk])),
                "task_ids_sha256": sha256_bytes(canonical_json_bytes([row["task_id"] for row in chunk])),
            })
    if len(preflight) != len(EXPECTED_ENVIRONMENTS) or len(shards) != EXPECTED_SHARD_COUNT:
        raise OfficialTestMaterializationContractError("derived materialization plan count differs")
    if Counter(shard["row_count"] for shard in shards) != {20: 90, 10: 45}:
        raise OfficialTestMaterializationContractError("derived shard sizes differ")
    return {
        "full_row_reference_sha256": sha256_bytes(canonical_json_bytes(list(rows))),
        "group_count": EXPECTED_GROUP_COUNT,
        "preflight": preflight,
        "preflight_count": len(preflight),
        "preflight_task_ids_sha256": sha256_bytes(canonical_json_bytes([row["task_id"] for row in preflight])),
        "row_count": len(rows),
        "shard_count": len(shards),
        "shards": shards,
        "shards_sha256": sha256_bytes(canonical_json_bytes(shards)),
    }


def capture_materialization_inputs(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    root = project_root.absolute()
    files: dict[str, Any] = {}
    values: dict[str, dict[str, Any]] = {}
    for name, expected in EXPECTED_REFERENCES.items():
        reference, value = _reference(root, name, expected)
        files[name] = reference
        if value is not None:
            values[name] = value
    official_payload = _read_regular(root, EXPECTED_REFERENCES["official_evaluation_contract"]["relative_path"], "official evaluation contract")
    official = _strict_json_bytes(official_payload, "official evaluation contract")
    train = _strict_json_bytes(_read_regular(root, EXPECTED_REFERENCES["train_materialization_contract"]["relative_path"], "train materialization contract"), "train materialization contract")
    index = _strict_json_bytes(_read_regular(root, EXPECTED_REFERENCES["source_index"]["relative_path"], "source index"), "source index")
    rows, summary = _validate_source_index(index)
    evidence = values["source_index_evidence"]
    report = values["source_index_report"]
    if evidence.get("status") != "recorded" or report.get("status") != "complete" or evidence.get("outcome", {}).get("kind") != "source-index-passed" or report.get("outcome", {}).get("kind") != "source-index-passed":
        raise OfficialTestMaterializationContractError("source-index terminal outcome differs")
    index_reference = evidence.get("index_reference")
    if not isinstance(index_reference, dict) or index_reference.get("file_sha256") != EXPECTED_REFERENCES["source_index"]["file_sha256"]:
        raise OfficialTestMaterializationContractError("source-index evidence does not bind index")
    policy = official.get("materialization_policy")
    if type(policy) is not dict or policy.get("sharding", {}).get("rows_per_shard") != ROWS_PER_SHARD or policy.get("preflight", {}).get("one_row_per_environment") is not True:
        raise OfficialTestMaterializationContractError("official materialization policy differs")
    if policy.get("behavioral_label_protocol", {}).get("protocol_reference", {}).get("file_sha256") != EXPECTED_REFERENCES["train_materialization_contract"]["file_sha256"]:
        raise OfficialTestMaterializationContractError("label protocol reference differs")
    if train.get("model", {}).get("revision") != "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e" or train.get("model", {}).get("runtime_device_policy") != "mps-float16-required-for-recorded-full-run":
        raise OfficialTestMaterializationContractError("train model policy differs")
    return {
        "files": files,
        "files_sha256": sha256_bytes(canonical_json_bytes(files)),
        "materialization_plan": _derive_plan(rows),
        "predecessor_git": {"commit": SOURCE_INDEX_RESULT_COMMIT, "tree": SOURCE_INDEX_RESULT_TREE},
        "source_summary": {
            "difficulty_counts": deepcopy(summary["difficulty_counts"]),
            "environment_counts": deepcopy(summary["environment_counts"]),
            "group_inventory_sha256": summary["group_inventory_sha256"],
            "source_row_order_sha256": summary["source_row_order_sha256"],
            "task_id_order_sha256": summary["task_id_order_sha256"],
        },
        "scientific_materialization_policy": deepcopy(policy),
        "train_protocol": {
            "local_protocol": deepcopy(train["local_protocol"]),
            "model": deepcopy(train["model"]),
            "toolchain": deepcopy(train["toolchain"]),
        },
    }


def capture_contract_implementation(project_root: Path = PROJECT_ROOT) -> dict[str, Any]:
    files: dict[str, Any] = {}
    for relative in IMPLEMENTATION_RELATIVE_PATHS:
        payload = _read_regular(project_root, relative, f"implementation {relative}")
        files[relative] = {"file_sha256": sha256_bytes(payload), "size_bytes": len(payload)}
    return {"files": files, "files_sha256": sha256_bytes(canonical_json_bytes(files))}


def _persistence_policy() -> dict[str, Any]:
    return {
        "attempt_limit_per_stage": 1,
        "candidate_directories": {
            "features": FEATURE_CANDIDATE_RELATIVE_PATH,
            "labels": LABEL_CANDIDATE_RELATIVE_PATH,
            "preflight": PREFLIGHT_CANDIDATE_RELATIVE_PATH,
            "readiness": READINESS_CANDIDATE_RELATIVE_PATH,
        },
        "complete_verified_shard_resume_allowed": True,
        "crash_or_warning_after_stage_marker": "preserve-candidate-and-fail-terminal-no-retry",
        "durable_marker_before_model_tokenizer_or_numeric_operation": True,
        "evidence_paths": {
            "features": FEATURE_EVIDENCE_RELATIVE_PATH,
            "labels": LABEL_EVIDENCE_RELATIVE_PATH,
            "preflight": PREFLIGHT_EVIDENCE_RELATIVE_PATH,
            "readiness": READINESS_EVIDENCE_RELATIVE_PATH,
        },
        "evidence_published_last_after_strict_verification": True,
        "final_local_root": LOCAL_ROOT_RELATIVE_PATH,
        "first_warning_is_terminal": True,
        "local_layout": {
            "compact_feature_report": f"{LOCAL_ROOT_RELATIVE_PATH}/consolidated/features.v2.json",
            "compact_feature_tensors": f"{LOCAL_ROOT_RELATIVE_PATH}/consolidated/features.v2.safetensors",
            "compact_labels": f"{LOCAL_ROOT_RELATIVE_PATH}/consolidated/labels.v2.json",
            "feature_shard_report_template": f"{LOCAL_ROOT_RELATIVE_PATH}/features/{{shard_id}}.v2.json",
            "feature_shard_tensors_template": f"{LOCAL_ROOT_RELATIVE_PATH}/features/{{shard_id}}.v2.safetensors",
            "label_shard_report_template": f"{LOCAL_ROOT_RELATIVE_PATH}/labels/{{shard_id}}.v2.json",
            "preflight_feature_report": f"{LOCAL_ROOT_RELATIVE_PATH}/preflight/features.v2.json",
            "preflight_feature_tensors": f"{LOCAL_ROOT_RELATIVE_PATH}/preflight/features.v2.safetensors",
            "preflight_label_report": f"{LOCAL_ROOT_RELATIVE_PATH}/preflight/labels.v2.json",
            "readiness_report": f"{LOCAL_ROOT_RELATIVE_PATH}/consolidated/readiness.v2.json",
        },
        "manual_candidate_cleanup_or_retry": False,
        "marker_status_by_stage": {
            "features": "official_test_materialization_v2_features_boundary_armed",
            "labels": "official_test_materialization_v2_labels_boundary_armed",
            "preflight": "official_test_materialization_v2_preflight_boundary_armed",
            "readiness": "official_test_materialization_v2_readiness_boundary_armed",
        },
        "no_clobber_hard_link_or_exclusive_rename": True,
        "orphan_or_impossible_state_is_fail_closed": True,
        "preflight_rows_recomputed_in_full_shards_not_substituted": True,
        "symlink_or_path_escape_rejected": True,
        "tracked_evidence_raw_free": True,
        "tracked_evidence_forbidden_keys": sorted(_RAW_CONTRACT_KEYS | {"label", "labels", "records", "task_ids", "observations", "scaler", "coefficient", "intercept"}),
        "result_schema": {
            "checkpoint_metadata": None,
            "compact_feature_tensors_exact": {
                "hidden_states": {"dtype": "float32", "shape": [2250, 29, 2048]},
                "input_token_counts": {"dtype": "int64", "shape": [2250]},
                "layer_indices": {"dtype": "int64", "shape": [29], "values": list(range(29))},
                "task_ids": {"dtype": "int64", "shape": [2250]},
            },
            "evidence_top_level_fields_exact_by_stage": {
                "features": ["artifact_namespace", "boundaries", "contract", "execution", "inventory", "outcome", "preflight", "scope", "semantic_sha256", "source", "status"],
                "labels": ["artifact_namespace", "boundaries", "contract", "execution", "inventory", "outcome", "preflight", "scope", "semantic_sha256", "source", "status"],
                "preflight": ["artifact_namespace", "boundaries", "contract", "execution", "inventory", "outcome", "scope", "semantic_sha256", "source", "status"],
                "readiness": ["artifact_namespace", "boundaries", "contract", "execution", "inventory", "outcome", "scope", "semantic_sha256", "source", "status", "upstream"],
            },
            "feature_shard_tensors_exact": {
                "hidden_states": {"dtype": "float32", "shape": ["row_count", 29, 2048]},
                "input_token_counts": {"dtype": "int64", "shape": ["row_count"]},
                "layer_indices": {"dtype": "int64", "shape": [29], "values": list(range(29))},
                "task_ids": {"dtype": "int64", "shape": ["row_count"]},
            },
            "marker_top_level_fields_exact": ["artifact_namespace", "attempt_number", "contract", "execution", "plan", "scope", "semantic_sha256", "source", "stage", "status"],
            "preflight_terminal_outcomes": ["infrastructure-passed", "warning-captured", "operation-failed-without-warning"],
            "readiness_required_checks": ["exact-source-order-2250", "label-observation-all-2250-including-null", "feature-row-all-2250-finite-nonzero", "feature-shape-2250x29x2048", "label-feature-source-order-exact"],
            "warning_metadata": {
                "absolute_paths_allowed": False,
                "category_module_and_qualname_required": True,
                "first_warning_only": True,
                "locals_captured": False,
                "message_bounded_and_control_free": True,
                "trace_frames_sanitized": True,
            },
        },
    }


def build_materialization_contract(*, input_anchors: Mapping[str, Any], implementation: Mapping[str, Any]) -> dict[str, Any]:
    value: dict[str, Any] = {
        "artifact_namespace": ARTIFACT_NAMESPACE,
        "authoring_boundary": {
            "contract_author_read_existing_source_index_rows_for_plan_derivation": True,
            "contract_author_persisted_raw_instruction_answer_tools": False,
            "feature_materialization_executed": False,
            "label_materialization_executed": False,
            "model_or_tokenizer_loaded": False,
            "network_accessed": False,
            "official_test_metric_or_performance_observed": False,
            "prediction_or_metric_computed": False,
            "qwen_or_numeric_packages_imported": False,
            "source_index_rows_redecoded_from_parquet": False,
        },
        "contract_version": CONTRACT_VERSION,
        "execution_order": {
            "commands": ["verify-input", "preflight", "materialize-labels", "materialize-features", "readiness", "verify"],
            "preflight": "one-shot-15-row-infrastructure-check",
            "stages": [
                "commit-this-contract-and-future-runner-before-model-access",
                "preflight-then-commit-terminal-evidence",
                "labels-then-commit-terminal-evidence",
                "features-then-commit-terminal-evidence",
                "readiness-then-commit-terminal-evidence",
                "stop-before-any-prediction-or-metric",
            ],
            "training_or_official_evaluation_allowed": False,
        },
        "git_checkpoint_policy": {
            "feature_evidence_must_be_committed_in_clean_descendant_before_readiness_marker": True,
            "label_evidence_must_be_committed_in_clean_descendant_before_feature_marker": True,
            "preflight_evidence_must_be_committed_in_clean_descendant_before_label_marker": True,
            "readiness_evidence_must_be_committed_before_any_prediction_or_metric": True,
            "runner_sources_and_input_anchors_must_remain_byte_exact_across_all_checkpoints": True,
            "untracked_or_modified_expected_evidence_blocks_next_stage": True,
        },
        "future_execution": {
            "contract_commit_must_precede_any_qwen_or_tokenizer_access": True,
            "future_runner_commit_must_be_clean_descendant": True,
            "no_path_source_shard_or_policy_override": True,
            "planned_runner_paths": list(PLANNED_RUNNER_RELATIVE_PATHS),
            "runner_paths_absent_in_contract_commit": list(PLANNED_RUNNER_RELATIVE_PATHS),
            "synthetic_only_runner_tests_before_production": True,
        },
        "implementation": deepcopy(dict(implementation)),
        "inputs": deepcopy(dict(input_anchors)),
        "persistence": _persistence_policy(),
        "runtime_policy": {
            "attention_implementation": "eager",
            "device_dtype": "mps-float16-required-for-recorded-full-run",
            "model_repository": "Qwen/Qwen3-1.7B",
            "model_revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
            "network_allowed": False,
            "root_lock_sha256": EXPECTED_REFERENCES["root_lock"]["file_sha256"],
            "silent_mps_fallback": False,
            "unknown_official_token_lengths_must_fail_if_caps_exceeded_not_trigger_truncation_or_policy_change": True,
        },
        "scope": CONTRACT_SCOPE,
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def _scan_raw_keys(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, item in value.items():
            if key in _RAW_CONTRACT_KEYS:
                raise OfficialTestMaterializationContractError(f"raw key forbidden in contract at {path}.{key}")
            _scan_raw_keys(item, f"{path}.{key}")
    elif type(value) is list:
        for index, item in enumerate(value):
            _scan_raw_keys(item, f"{path}[{index}]")


def validate_materialization_contract(value: Any, *, expected_inputs: Mapping[str, Any], expected_implementation: Mapping[str, Any]) -> None:
    if type(value) is not dict:
        raise OfficialTestMaterializationContractError("contract must be an object")
    _assert_json_safe(value)
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise OfficialTestMaterializationContractError("contract semantic hash mismatch")
    _scan_raw_keys(value)
    expected = build_materialization_contract(input_anchors=expected_inputs, implementation=expected_implementation)
    if canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise OfficialTestMaterializationContractError("contract differs from fixed derivation")


def pretty_json_bytes(value: Mapping[str, Any]) -> bytes:
    return (json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _write_json_no_clobber(path: Path, payload: bytes, *, root: Path) -> str:
    _assert_no_symlink_components(root, path, "contract destination")
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_components(root, path.parent, "contract parent")
    candidates = tuple(path.parent.glob(f".{path.name}.*.candidate"))
    fixed_candidate = path.parent / f".{path.name}.candidate"
    if fixed_candidate.exists() or fixed_candidate.is_symlink() or candidates:
        raise OfficialTestMaterializationContractError("stale contract candidate exists")
    if path.exists() or path.is_symlink():
        if path.is_file() and not path.is_symlink() and path.read_bytes() == payload:
            return "unchanged"
        raise OfficialTestMaterializationContractError("refusing to overwrite distinct contract bytes")
    with NamedTemporaryFile(mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".candidate", delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        if temporary.read_bytes() != payload:
            raise OfficialTestMaterializationContractError("candidate verification failed")
        try:
            os.link(temporary, path)
        except FileExistsError as error:
            raise OfficialTestMaterializationContractError("competing contract destination exists") from error
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()
    return "created"


def write_materialization_contract_atomic(value: Mapping[str, Any], *, project_root: Path = PROJECT_ROOT) -> str:
    root = project_root.absolute()
    assert_authoring_git_boundary(root)
    expected_inputs = capture_materialization_inputs(root)
    expected_implementation = capture_contract_implementation(root)
    validate_materialization_contract(value, expected_inputs=expected_inputs, expected_implementation=expected_implementation)
    destination = root / CONTRACT_RELATIVE_PATH
    return _write_json_no_clobber(destination, pretty_json_bytes(value), root=root)


def assert_materialization_contract_matches(path: Path, expected: Mapping[str, Any], *, project_root: Path = PROJECT_ROOT) -> None:
    root = project_root.absolute()
    destination = (root / CONTRACT_RELATIVE_PATH).absolute()
    if path.absolute() != destination:
        raise OfficialTestMaterializationContractError("contract verifier accepts only fixed destination")
    payload = _read_regular(root, CONTRACT_RELATIVE_PATH, "tracked materialization contract")
    value = _strict_json_bytes(payload, "tracked materialization contract")
    validate_materialization_contract(value, expected_inputs=capture_materialization_inputs(root), expected_implementation=capture_contract_implementation(root))
    if payload != pretty_json_bytes(expected):
        raise OfficialTestMaterializationContractError("tracked contract bytes differ from fresh derivation")
