"""Bounded oracle-route Qwen final-answer diagnostic and verification."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import time
from typing import Any, Callable, Mapping, Sequence
import warnings

from agent_tool_reliability.evaluation import oracle_final_answer_contract as contract
from agent_tool_reliability.observability.agent_trace import (
    AgentTraceError,
    LOCAL_TRACE_ROOT,
    store_trace,
    trace_file_sha256,
    verify_stored_trace,
)
from agent_tool_reliability.observability.agent_trace_adapter import adapt_agent_event


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PREREGISTRATION_COMMIT = "02475d8df6c7eef7d4e97b53904e4acc33de3813"
EXECUTION_RELATIVE_PATHS = (
    "scripts/run_oracle_final_answer_diagnostic.py",
    "src/agent_tool_reliability/agent/oracle_final_answer_diagnostic.py",
)
ATTEMPT_SCOPE = "phase16-oracle-final-answer-attempt-v1"
RESULT_SCOPE = "phase16-oracle-final-answer-result-v1"
EVIDENCE_SCOPE = "phase16-oracle-final-answer-evidence-v1"
EXPRESSION_PATTERN = re.compile(
    r"^Three-step computation: First compute x = (.+?)\. Then compute y = "
    r"(.+?)\. Finally compute z = (.+?)\. Return only z\.$"
)
OUTPUT_PATTERN = re.compile(r"^<final>([-+]?\d+)</final>$")
MAX_INTEGER = 9_223_372_036_854_775_807


class OracleFinalAnswerError(RuntimeError):
    """The diagnostic input, generation, trace, or artifact differs."""


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    commit: str
    tree: str
    files: Mapping[str, str]

    def value(self) -> dict[str, Any]:
        return {
            "commit": self.commit,
            "files": dict(self.files),
            "preregistration_commit": PREREGISTRATION_COMMIT,
            "tree": self.tree,
        }


@dataclass(frozen=True, slots=True)
class OracleTask:
    task_id: int
    difficulty: str
    instruction: str
    expressions: tuple[str, str, str]
    expected_steps: tuple[str, str, str]


@dataclass(frozen=True, slots=True)
class GenerationObservation:
    decoded_output: str
    input_tokens: int
    output_tokens: int
    input_ids_sha256: str
    output_ids_sha256: str
    generation_seconds: float
    finish_reason: str


@dataclass(frozen=True, slots=True)
class DiagnosticPaths:
    project_root: Path
    attempt: Path
    result: Path
    evidence: Path
    report: Path
    trace_root: Path
    production: bool

    @classmethod
    def production_paths(cls) -> "DiagnosticPaths":
        return cls(
            project_root=PROJECT_ROOT,
            attempt=PROJECT_ROOT / contract.ATTEMPT_RELATIVE_PATH,
            result=PROJECT_ROOT / contract.RESULT_RELATIVE_PATH,
            evidence=PROJECT_ROOT / contract.EVIDENCE_RELATIVE_PATH,
            report=PROJECT_ROOT / contract.REPORT_RELATIVE_PATH,
            trace_root=LOCAL_TRACE_ROOT,
            production=True,
        )

    @classmethod
    def synthetic(cls, root: Path) -> "DiagnosticPaths":
        root = root.resolve()
        return cls(
            project_root=root,
            attempt=root / "local/attempt.v1.json",
            result=root / "local/result.v1.json",
            evidence=root / "tracked/evidence.v1.json",
            report=root / "tracked/report.v1.md",
            trace_root=root / "traces",
            production=False,
        )


def canonical_json_bytes(value: Any) -> bytes:
    return contract.canonical_json_bytes(value)


def pretty_json_bytes(value: Any) -> bytes:
    return contract.pretty_json_bytes(value)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = dict(value)
    payload.pop("semantic_sha256", None)
    return sha256_bytes(canonical_json_bytes(payload))


def with_semantic(value: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(value)
    result["semantic_sha256"] = semantic_sha256(result)
    return result


def q12(numerator: int, denominator: int) -> str:
    return format(
        (Decimal(numerator) / Decimal(denominator)).quantize(
            Decimal("0.000000000001"), rounding=ROUND_HALF_EVEN
        ),
        "f",
    )


def _git(*arguments: str) -> bytes:
    result = subprocess.run(["git", *arguments], cwd=PROJECT_ROOT, capture_output=True, check=False)
    if result.returncode != 0:
        raise OracleFinalAnswerError("Git provenance command failed")
    return result.stdout


def capture_execution_context() -> ExecutionContext:
    status = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=normal"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
    )
    if status.returncode != 0 or status.stdout:
        raise OracleFinalAnswerError("diagnostic requires a clean Git tree")
    commit = _git("rev-parse", "HEAD").decode().strip()
    tree = _git("rev-parse", "HEAD^{tree}").decode().strip()
    return ExecutionContext(
        commit,
        tree,
        {relative: sha256_file(PROJECT_ROOT / relative) for relative in EXECUTION_RELATIVE_PATHS},
    )


def verify_execution_context(value: Mapping[str, Any], *, production: bool) -> None:
    if set(value) != {"commit", "files", "preregistration_commit", "tree"}:
        raise OracleFinalAnswerError("execution context differs")
    if value["preregistration_commit"] != PREREGISTRATION_COMMIT:
        raise OracleFinalAnswerError("preregistration binding differs")
    if not production:
        return
    commit, tree, files = value["commit"], value["tree"], value["files"]
    if set(files) != set(EXECUTION_RELATIVE_PATHS):
        raise OracleFinalAnswerError("execution file inventory differs")
    if _git("rev-parse", f"{commit}^{{tree}}").decode().strip() != tree:
        raise OracleFinalAnswerError("execution tree differs")
    for relative in EXECUTION_RELATIVE_PATHS:
        if sha256_bytes(_git("cat-file", "blob", f"{commit}:{relative}")) != files[relative]:
            raise OracleFinalAnswerError("execution blob differs")
    if subprocess.run(
        ["git", "merge-base", "--is-ancestor", PREREGISTRATION_COMMIT, commit],
        cwd=PROJECT_ROOT,
        capture_output=True,
        check=False,
    ).returncode != 0:
        raise OracleFinalAnswerError("execution is not contract descendant")


def _assert_paths(paths: DiagnosticPaths) -> None:
    if paths.production:
        if paths != DiagnosticPaths.production_paths():
            raise OracleFinalAnswerError("production paths differ")
    elif paths.project_root.resolve().is_relative_to(PROJECT_ROOT.resolve()):
        raise OracleFinalAnswerError("synthetic root overlaps project")
    for path in (paths.attempt, paths.result, paths.evidence, paths.report, paths.trace_root):
        if path.is_symlink():
            raise OracleFinalAnswerError("diagnostic path cannot be symlink")


def _write_exclusive(path: Path, payload: bytes, mode: int, *, private_parent: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700 if private_parent else 0o755)
    if private_parent:
        os.chmod(path.parent, 0o700)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    with os.fdopen(descriptor, "wb", closefd=True) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    directory_descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory_descriptor)
    finally:
        os.close(directory_descriptor)


def parse_expression_plan(instruction: str) -> tuple[str, str, str]:
    match = EXPRESSION_PATTERN.fullmatch(instruction)
    if match is None:
        raise OracleFinalAnswerError("calculator instruction grammar differs")
    return match.group(1), match.group(2), match.group(3)


def _eval(node: ast.AST, variables: Mapping[str, int], allowed: set[str]) -> int:
    if isinstance(node, ast.Expression):
        return _eval(node.body, variables, allowed)
    if isinstance(node, ast.Constant) and type(node.value) is int:
        result = node.value
    elif isinstance(node, ast.Name) and node.id in allowed and node.id in variables:
        result = variables[node.id]
    elif isinstance(node, ast.BinOp):
        left, right = _eval(node.left, variables, allowed), _eval(node.right, variables, allowed)
        if isinstance(node.op, ast.Add): result = left + right
        elif isinstance(node.op, ast.Sub): result = left - right
        elif isinstance(node.op, ast.Mult): result = left * right
        elif isinstance(node.op, ast.FloorDiv) and right: result = left // right
        elif isinstance(node.op, ast.Mod) and right: result = left % right
        elif isinstance(node.op, ast.Pow) and 0 <= right <= 8: result = left**right
        else: raise OracleFinalAnswerError("arithmetic operator differs")
    else:
        raise OracleFinalAnswerError("arithmetic expression differs")
    if abs(result) > 9_223_372_036_854_775_807:
        raise OracleFinalAnswerError("arithmetic result exceeds bound")
    return result


def safe_evaluate(expression: str, variables: Mapping[str, int], step: int) -> int:
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError:
        raise OracleFinalAnswerError("arithmetic syntax differs") from None
    allowed = set(() if step == 1 else ("x",) if step == 2 else ("y",))
    return _eval(tree, variables, allowed)


def execute_oracle_tools(task: OracleTask) -> tuple[tuple[int, int, int], float]:
    variables: dict[str, int] = {}
    values = []
    started = time.monotonic_ns()
    for step, expression in enumerate(task.expressions, start=1):
        value = safe_evaluate(expression, variables, step)
        if str(value) != task.expected_steps[step - 1].strip():
            raise OracleFinalAnswerError("oracle tool output differs from verifier")
        variables["x" if step == 1 else "y" if step == 2 else "z"] = value
        values.append(value)
    finished = time.monotonic_ns()
    return tuple(values), (finished - started) / 1_000_000


def classify_output(decoded: str, observations: Sequence[int]) -> tuple[str, int | None]:
    match = OUTPUT_PATTERN.fullmatch(decoded.strip())
    if match is None:
        return "format_failure", None
    parsed = int(match.group(1))
    if parsed == observations[-1]:
        return "exact_match", parsed
    if parsed in observations[:-1]:
        return "result_ignore", parsed
    return "output_fabrication", parsed


def build_messages(task: OracleTask, observations: Sequence[int]) -> list[dict[str, str]]:
    payload = {
        "original_instruction": task.instruction,
        "verified_tool_observations": [str(value) for value in observations],
    }
    return [
        {"role": "system", "content": contract.build_contract()["generation"]["prompt_policy"]},
        {"role": "user", "content": canonical_json_bytes(payload).decode("utf-8")},
    ]


def load_production_tasks() -> tuple[OracleTask, OracleTask, OracleTask]:
    import pyarrow.parquet as parquet

    rows = parquet.read_table(PROJECT_ROOT / contract.SOURCE_RELATIVE_PATH).to_pylist()
    selected = {row["id"]: row for row in rows if row["id"] in contract.SELECTED_TASK_IDS}
    tasks = []
    for task_id in contract.SELECTED_TASK_IDS:
        row = selected[task_id]
        tasks.append(
            OracleTask(
                task_id=task_id,
                difficulty=row["difficulty"],
                instruction=row["instruction"],
                expressions=parse_expression_plan(row["instruction"]),
                expected_steps=tuple(json.loads(row["steps"])),
            )
        )
    return tuple(tasks)


def production_generate(tasks: Sequence[OracleTask], observations: Sequence[Sequence[int]]) -> tuple[GenerationObservation, ...]:
    import torch
    from transformers import AutoModelForCausalLM
    from agent_tool_reliability.models.provenance import (
        assert_model_manifest_matches,
        build_model_manifest,
        download_verified_model,
    )
    from agent_tool_reliability.models.qwen3 import load_verified_tokenizer
    from agent_tool_reliability.utils.runtime import RuntimeSelection, collect_runtime_diagnostics

    verified = download_verified_model(PROJECT_ROOT / "data/cache/huggingface/hub", offline=True)
    assert_model_manifest_matches(
        PROJECT_ROOT / "models/manifests/qwen3_1_7b.v1.json",
        build_model_manifest(verified),
    )
    selection = collect_runtime_diagnostics().selection
    if selection != RuntimeSelection(device="mps", dtype="float16", reason="mps_available"):
        raise OracleFinalAnswerError("final-answer generation requires MPS FP16")
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") not in (None, "", "0"):
        raise OracleFinalAnswerError("MPS fallback must be disabled")
    tokenizer = load_verified_tokenizer(verified)
    model = None
    try:
        loaded = AutoModelForCausalLM.from_pretrained(
            str(verified.snapshot_path),
            local_files_only=True,
            token=False,
            trust_remote_code=False,
            use_safetensors=True,
            weights_only=True,
            torch_dtype=torch.float16,
            attn_implementation="eager",
            output_loading_info=True,
        )
        if not isinstance(loaded, tuple) or len(loaded) != 2:
            raise OracleFinalAnswerError("model loading information differs")
        model, loading = loaded
        if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise OracleFinalAnswerError("model loading keys differ")
        model.eval()
        model.to("mps")
        torch.mps.synchronize()
        if type(model).__name__ != "Qwen3ForCausalLM" or int(model.num_parameters()) != 1_720_574_976:
            raise OracleFinalAnswerError("model identity differs")
        results = []
        for task, tool_values in zip(tasks, observations, strict=True):
            encoded = tokenizer.apply_chat_template(
                build_messages(task, tool_values),
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=True,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]
            input_count = int(input_ids.shape[1])
            if not 1 <= input_count <= 2048:
                raise OracleFinalAnswerError("final-answer input token count differs")
            input_values = [int(value) for value in input_ids[0].tolist()]
            input_ids = input_ids.to("mps")
            attention_mask = attention_mask.to("mps")
            started = time.monotonic_ns()
            with torch.inference_mode():
                generated = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    repetition_penalty=1.0,
                    num_beams=1,
                    num_return_sequences=1,
                    max_new_tokens=32,
                    use_cache=True,
                    output_scores=False,
                    output_logits=False,
                    output_hidden_states=False,
                    output_attentions=False,
                    return_dict_in_generate=True,
                    eos_token_id=[151645, 151643],
                    pad_token_id=151643,
                    logits_to_keep=1,
                )
            torch.mps.synchronize()
            seconds = (time.monotonic_ns() - started) / 1_000_000_000
            suffix = generated.sequences[0, input_count:]
            output_values = [int(value) for value in suffix.tolist()]
            finish = "eos" if output_values and output_values[-1] in (151645, 151643) else "length" if len(output_values) >= 32 else "stopped"
            decode_values = output_values[:-1] if finish == "eos" else output_values
            decoded = tokenizer.decode(
                decode_values,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            results.append(
                GenerationObservation(
                    decoded_output=decoded,
                    input_tokens=input_count,
                    output_tokens=len(output_values),
                    input_ids_sha256=sha256_bytes(canonical_json_bytes(input_values)),
                    output_ids_sha256=sha256_bytes(canonical_json_bytes(output_values)),
                    generation_seconds=seconds,
                    finish_reason=finish,
                )
            )
        return tuple(results)
    finally:
        model = None
        gc.collect()
        if hasattr(torch, "mps"):
            torch.mps.synchronize()
            torch.mps.empty_cache()
            torch.mps.synchronize()


def trace_id(task_id: int, semantic: str) -> str:
    return sha256_bytes(f"{semantic}:{task_id}:final".encode("utf-8"))[:32]


def _record_task(
    task: OracleTask,
    observations: Sequence[int],
    tool_latency_ms: float,
    generated: GenerationObservation,
    paths: DiagnosticPaths,
    semantic: str,
) -> dict[str, Any]:
    category, parsed = classify_output(generated.decoded_output, observations)
    event = {
        "adapter_schema_version": 1,
        "trace_id": trace_id(task.task_id, semantic),
        "task_id": f"{task.task_id}:final",
        "query": canonical_json_bytes(
            {"instruction": task.instruction, "verified_tool_observations": list(observations)}
        ).decode("utf-8"),
        "probe_probability": None,
        "route": "tool",
        "tool": "oracle_three_step_calculator",
        "tool_started_monotonic_ns": 0,
        "tool_finished_monotonic_ns": int(round(tool_latency_ms * 1_000_000)),
        "tool_result": {"final": observations[-1], "observations": list(observations)},
        "verifier": "passed" if category == "exact_match" else "failed",
        "retry_count": 0,
        "final_status": "success" if category == "exact_match" else "failed",
        "input_tokens": generated.input_tokens,
        "output_tokens": generated.output_tokens,
    }
    trace = adapt_agent_event(event)
    path = store_trace(trace, root=paths.trace_root)
    return {
        "category": category,
        "decoded_output": generated.decoded_output,
        "difficulty": task.difficulty,
        "finish_reason": generated.finish_reason,
        "generation_seconds": generated.generation_seconds,
        "input_ids_sha256": generated.input_ids_sha256,
        "input_tokens": generated.input_tokens,
        "observations": list(observations),
        "output_ids_sha256": generated.output_ids_sha256,
        "output_tokens": generated.output_tokens,
        "parsed_value": parsed,
        "task_id": task.task_id,
        "tool_latency_ms": tool_latency_ms,
        "trace_id": trace["trace_id"],
        "trace_mode": stat.S_IMODE(path.stat().st_mode),
        "trace_sha256": trace_file_sha256(trace),
    }


def execute_diagnostic(
    paths: DiagnosticPaths,
    tasks: Sequence[OracleTask],
    generator: Callable[[Sequence[OracleTask], Sequence[Sequence[int]]], Sequence[GenerationObservation]],
    semantic: str,
) -> tuple[dict[str, Any], ...]:
    tool_values, latencies = [], []
    for task in tasks:
        values, latency = execute_oracle_tools(task)
        tool_values.append(values)
        latencies.append(latency)
    generations = tuple(generator(tasks, tool_values))
    if len(generations) != len(tasks):
        raise OracleFinalAnswerError("generation count differs")
    return tuple(
        _record_task(task, values, latency, generated, paths, semantic)
        for task, values, latency, generated in zip(
            tasks, tool_values, latencies, generations, strict=True
        )
    )


def _aggregate(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = {key: 0 for key in ("exact_match", "result_ignore", "output_fabrication", "format_failure")}
    for item in records:
        counts[item["category"]] += 1
    return {
        "assigned_count": 3,
        "category_counts": counts,
        "exact_match_rate_q12": q12(counts["exact_match"], 3),
        "generation_seconds_sum": sum(item["generation_seconds"] for item in records),
        "input_tokens_sum": sum(item["input_tokens"] for item in records),
        "output_tokens_sum": sum(item["output_tokens"] for item in records),
        "tool_call_count": 9,
        "trace_count": 3,
        "trace_sha256_inventory": sha256_bytes(
            canonical_json_bytes([item["trace_sha256"] for item in records])
        ),
    }


def _result_value(records: Sequence[Mapping[str, Any]], context: ExecutionContext) -> dict[str, Any]:
    return with_semantic(
        {
            "aggregate": _aggregate(records),
            "contract_semantic_sha256": contract.verify()["semantic_sha256"],
            "execution": context.value(),
            "records": [dict(item) for item in records],
            "scope": RESULT_SCOPE,
            "status": "complete",
        }
    )


def render_report(result: Mapping[str, Any]) -> bytes:
    aggregate, counts = result["aggregate"], result["aggregate"]["category_counts"]
    lines = [
        "# Qwen3-1.7B oracle-route final-answer diagnostic",
        "",
        "이 결과는 같은 prior-exposed CalculatorEnv 3개를 oracle all-tool로 실행한 downstream 진단 control이다.",
        "Oracle route는 deployable routing policy나 winner가 아니다.",
        "",
        "## Results",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Assigned | {aggregate['assigned_count']} |",
        f"| Exact match | {counts['exact_match']}/3 (`{aggregate['exact_match_rate_q12']}`) |",
        f"| Result-Ignore | {counts['result_ignore']} |",
        f"| Output-Fabrication | {counts['output_fabrication']} |",
        f"| Format failure | {counts['format_failure']} |",
        f"| Oracle tool calls | {aggregate['tool_call_count']} |",
        "",
        "## Boundaries",
        "",
        "- Same three result-informed CalculatorEnv tasks; no generalization claim.",
        "- Oracle route isolates downstream generation and is not a deployable routing winner.",
        "- Model output, raw prompt, task IDs, and tool results remain local-only.",
        "- Strict replay reparses stored output and reexecutes tools without regenerating model output.",
        "",
    ]
    return "\n".join(lines).encode("utf-8")


def _evidence_value(result: Mapping[str, Any], result_sha: str, report_sha: str) -> dict[str, Any]:
    return with_semantic(
        {
            "aggregate": dict(result["aggregate"]),
            "boundaries": {
                "generalization_or_unbiased_claim": False,
                "oracle_is_deployable_policy": False,
                "raw_or_per_row_values_tracked": False,
                "strict_replay_regenerates_model_output": False,
            },
            "contract_semantic_sha256": result["contract_semantic_sha256"],
            "execution": dict(result["execution"]),
            "local_result_sha256": result_sha,
            "report_sha256": report_sha,
            "scope": EVIDENCE_SCOPE,
            "status": "verified",
        }
    )


def _load_strict(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise OracleFinalAnswerError("diagnostic artifact is missing")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
        raise OracleFinalAnswerError("diagnostic artifact JSON differs") from None
    if type(value) is not dict or value.get("semantic_sha256") != semantic_sha256(value):
        raise OracleFinalAnswerError("diagnostic artifact semantic differs")
    return value


def inspect_state(paths: DiagnosticPaths) -> str:
    _assert_paths(paths)
    state = tuple(
        path.exists() or path.is_symlink()
        for path in (paths.attempt, paths.result, paths.report, paths.evidence)
    )
    if state == (False, False, False, False):
        return "start"
    if state == (True, True, True, True):
        return "complete"
    return "terminal-incomplete"


def verify_input() -> dict[str, Any]:
    value = contract.verify()
    return {
        "contract_semantic_sha256": value["semantic_sha256"],
        "production_state": inspect_state(DiagnosticPaths.production_paths()),
        "runtime_operation_performed": False,
        "task_count": 3,
    }


def run_once(
    paths: DiagnosticPaths,
    *,
    context: ExecutionContext,
    task_loader: Callable[[], Sequence[OracleTask]] = load_production_tasks,
    generator: Callable[[Sequence[OracleTask], Sequence[Sequence[int]]], Sequence[GenerationObservation]] = production_generate,
) -> dict[str, Any]:
    _assert_paths(paths)
    contract_value = contract.verify()
    if inspect_state(paths) != "start":
        raise OracleFinalAnswerError("final-answer diagnostic cannot be retried")
    marker = {
        "contract_semantic_sha256": contract_value["semantic_sha256"],
        "execution": context.value(),
        "same_version_retry_allowed": False,
        "scope": ATTEMPT_SCOPE,
    }
    _write_exclusive(paths.attempt, pretty_json_bytes(marker), 0o600, private_parent=True)
    tasks = tuple(task_loader())
    if tuple(task.task_id for task in tasks) != contract.SELECTED_TASK_IDS:
        raise OracleFinalAnswerError("diagnostic task order differs")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        records = execute_diagnostic(paths, tasks, generator, contract_value["semantic_sha256"])
    if caught:
        raise OracleFinalAnswerError("warning during final-answer diagnostic")
    result = _result_value(records, context)
    result_payload = pretty_json_bytes(result)
    _write_exclusive(paths.result, result_payload, 0o600, private_parent=True)
    report = render_report(result)
    _write_exclusive(paths.report, report, 0o644, private_parent=False)
    evidence = _evidence_value(result, sha256_bytes(result_payload), sha256_bytes(report))
    _write_exclusive(paths.evidence, pretty_json_bytes(evidence), 0o644, private_parent=False)
    verify_result(paths, strict_replay=False)
    return result


def _verify_traces(paths: DiagnosticPaths, result: Mapping[str, Any]) -> None:
    for item in result["records"]:
        if item["trace_mode"] != 0o600:
            raise OracleFinalAnswerError("diagnostic trace permission differs")
        try:
            trace = verify_stored_trace(item["trace_id"], root=paths.trace_root)
        except AgentTraceError:
            raise OracleFinalAnswerError("diagnostic stored trace invalid") from None
        if trace_file_sha256(trace) != item["trace_sha256"]:
            raise OracleFinalAnswerError("diagnostic trace hash differs")


def _strict_replay(tasks: Sequence[OracleTask], result: Mapping[str, Any]) -> None:
    replay = []
    for task, record in zip(tasks, result["records"], strict=True):
        observations, _ = execute_oracle_tools(task)
        category, parsed = classify_output(record["decoded_output"], observations)
        replay.append((category, parsed, list(observations)))
    observed = [
        (item["category"], item["parsed_value"], item["observations"])
        for item in result["records"]
    ]
    if replay != observed:
        raise OracleFinalAnswerError("diagnostic strict replay differs")


def verify_result(
    paths: DiagnosticPaths,
    *,
    strict_replay: bool,
    task_loader: Callable[[], Sequence[OracleTask]] = load_production_tasks,
) -> dict[str, Any]:
    _assert_paths(paths)
    contract_value = contract.verify()
    if inspect_state(paths) != "complete":
        raise OracleFinalAnswerError("diagnostic durable state incomplete")
    result, evidence = _load_strict(paths.result), _load_strict(paths.evidence)
    marker = json.loads(paths.attempt.read_text(encoding="utf-8"))
    if (
        marker.get("scope") != ATTEMPT_SCOPE
        or marker.get("execution") != result.get("execution")
        or result.get("scope") != RESULT_SCOPE
        or result.get("contract_semantic_sha256") != contract_value["semantic_sha256"]
    ):
        raise OracleFinalAnswerError("diagnostic binding differs")
    verify_execution_context(result["execution"], production=paths.production)
    _verify_traces(paths, result)
    if result["aggregate"] != _aggregate(result["records"]):
        raise OracleFinalAnswerError("diagnostic aggregate differs")
    report = render_report(result)
    if paths.report.read_bytes() != report:
        raise OracleFinalAnswerError("diagnostic report differs")
    expected_evidence = _evidence_value(result, sha256_file(paths.result), sha256_bytes(report))
    if canonical_json_bytes(evidence) != canonical_json_bytes(expected_evidence):
        raise OracleFinalAnswerError("diagnostic evidence differs")
    if strict_replay:
        _strict_replay(tuple(task_loader()), result)
    return result
