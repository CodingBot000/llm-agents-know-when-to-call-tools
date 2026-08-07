from copy import deepcopy
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_tool_reliability.datasets.when2tool import When2ToolTask, task_sha256
from agent_tool_reliability.evaluation.label_protocol import (
    GeneratedRound,
    LabelArtifactError,
    LabelGenerationError,
    LabelProtocolError,
    observe_task,
)
from agent_tool_reliability.models.provenance import (
    DEFAULT_SOURCE,
    VerifiedModelSnapshot,
    write_json_atomic,
)
from agent_tool_reliability.models.qwen3_generation import (
    EXPECTED_PARAMETER_COUNT,
    EXPECTED_SELECTED_IDS,
    LabelGenerationRun,
    LabelInputError,
    LabelModelRuntimeSummary,
    build_label_protocol_config,
    build_label_report,
    run_qwen_label_generation,
    source_semantic_hashes,
    tokenize_label_inputs,
    verify_label_report,
)
from agent_tool_reliability.utils.runtime import RuntimeSelection
from scripts.generate_qwen3_labels import (
    _build_result_evidence,
    _verify_result_evidence,
    _write_verified_evidence_atomic,
    _write_verified_report_atomic,
)


def synthetic_tasks() -> list[When2ToolTask]:
    tasks = []
    for index, task_id in enumerate(EXPECTED_SELECTED_IDS):
        tasks.append(
            When2ToolTask(
                id=task_id,
                difficulty="easy" if index < 4 else "medium" if index < 8 else "hard",
                multi_step=False,
                instruction=f"Synthetic arithmetic instruction {index}.",
                env_name="CalculatorEnv",
                tools=("evaluate_expression", "get_last_result", "clear_last_result"),
                parameters={},
                answer=str(index + 10),
                steps=(),
                tags=("calculator", "single_round"),
            )
        )
    return tasks


def synthetic_manifest() -> dict:
    rows = []
    for task in synthetic_tasks():
        rows.append(
            {
                "id": task.id,
                "difficulty": task.difficulty,
                "semantic_sha256": task_sha256(task),
            }
        )
    return {
        "selection": {
            "selected_ids": list(EXPECTED_SELECTED_IDS),
            "selected_rows": rows,
            "semantic_rows_sha256": "f" * 64,
        }
    }


class _FakeTokenizer:
    def __init__(self, *, extra_tokens: int = 0) -> None:
        self.extra_tokens = extra_tokens
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((deepcopy(messages), deepcopy(kwargs)))
        count = 40 + len(messages[-1]["content"]) % 7 + self.extra_tokens
        return {
            "input_ids": list(range(count)),
            "attention_mask": [1] * count,
        }


class Qwen3LabelGenerationTest(unittest.TestCase):
    def test_result_evidence_anchors_report_contracts_runtime_and_code(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            report_path = root / "report.json"
            evidence_path = root / "evidence.json"
            contract_paths = {
                name: root / name
                for name in ("model", "dataset", "phase1c", "labels")
            }
            implementation_paths = {"implementation.py": root / "implementation.py"}
            uv_lock = root / "uv.lock"
            for name, path in {
                **contract_paths,
                **implementation_paths,
                "uv": uv_lock,
            }.items():
                write_json_atomic(path, {"fixture": name})
            write_json_atomic(report_path, {"stable": "report bytes"})
            verified_report = {
                "protocol": {"initial_tokenization_sha256": "a" * 64},
                "runtime": {
                    "device": "mps",
                    "dtype": "float16",
                    "reason": "mps_available",
                },
                "summary": {"task_count": 12, "probe_eligible": False},
            }
            runtime = {
                "python": {
                    "version": "3.11.15",
                    "target": "3.11",
                    "matches_target": True,
                },
                "platform": {"system": "Darwin", "machine": "arm64"},
                "packages": {
                    "numpy": "2.2.6",
                    "safetensors": "0.5.3",
                    "torch": "2.6.0",
                    "transformers": "4.55.2",
                },
                "torch": {
                    "version": "2.6.0",
                    "mps_backend_present": True,
                    "mps_built": True,
                    "mps_available": True,
                    "cuda_available": False,
                    "deterministic_algorithms_enabled": False,
                },
                "selection": verified_report["runtime"],
            }
            evidence = _build_result_evidence(
                report_path=report_path,
                verified_report=verified_report,
                model_manifest_path=contract_paths["model"],
                dataset_manifest_path=contract_paths["dataset"],
                phase1c_protocol_path=contract_paths["phase1c"],
                label_protocol_path=contract_paths["labels"],
                implementation_paths=implementation_paths,
                uv_lock_path=uv_lock,
                recorded_runtime=runtime,
            )
            write_json_atomic(evidence_path, evidence)
            _verify_result_evidence(
                evidence_path,
                report_path=report_path,
                verified_report=verified_report,
                model_manifest_path=contract_paths["model"],
                dataset_manifest_path=contract_paths["dataset"],
                phase1c_protocol_path=contract_paths["phase1c"],
                label_protocol_path=contract_paths["labels"],
                implementation_paths=implementation_paths,
                uv_lock_path=uv_lock,
            )

            cpu_report = deepcopy(verified_report)
            cpu_report["runtime"] = {
                "device": "cpu",
                "dtype": "float32",
                "reason": "mps_backend_absent",
            }
            cpu_runtime = deepcopy(runtime)
            cpu_runtime["platform"] = {"system": "Linux", "machine": "x86_64"}
            cpu_runtime["selection"] = cpu_report["runtime"]
            cpu_runtime["torch"].update(
                {
                    "mps_backend_present": False,
                    "mps_built": False,
                    "mps_available": False,
                    "cuda_available": True,
                }
            )
            cpu_evidence_path = root / "cpu-evidence.json"
            write_json_atomic(
                cpu_evidence_path,
                _build_result_evidence(
                    report_path=report_path,
                    verified_report=cpu_report,
                    model_manifest_path=contract_paths["model"],
                    dataset_manifest_path=contract_paths["dataset"],
                    phase1c_protocol_path=contract_paths["phase1c"],
                    label_protocol_path=contract_paths["labels"],
                    implementation_paths=implementation_paths,
                    uv_lock_path=uv_lock,
                    recorded_runtime=cpu_runtime,
                ),
            )
            _verify_result_evidence(
                cpu_evidence_path,
                report_path=report_path,
                verified_report=cpu_report,
                model_manifest_path=contract_paths["model"],
                dataset_manifest_path=contract_paths["dataset"],
                phase1c_protocol_path=contract_paths["phase1c"],
                label_protocol_path=contract_paths["labels"],
                implementation_paths=implementation_paths,
                uv_lock_path=uv_lock,
            )

            anchored_path = root / "anchored-evidence.json"
            write_json_atomic(anchored_path, {"previous": "valid anchor"})
            previous_anchor = anchored_path.read_bytes()
            invalid_evidence = deepcopy(evidence)
            invalid_evidence["runtime"]["python"]["version"] = "3.11.14"
            with self.assertRaisesRegex(LabelArtifactError, "runtime differs"):
                _write_verified_evidence_atomic(
                    anchored_path,
                    invalid_evidence,
                    report_path=report_path,
                    verified_report=verified_report,
                    model_manifest_path=contract_paths["model"],
                    dataset_manifest_path=contract_paths["dataset"],
                    phase1c_protocol_path=contract_paths["phase1c"],
                    label_protocol_path=contract_paths["labels"],
                    implementation_paths=implementation_paths,
                    uv_lock_path=uv_lock,
                )
            self.assertEqual(anchored_path.read_bytes(), previous_anchor)
            self.assertEqual(list(root.glob(".*.candidate")), [])

            write_json_atomic(report_path, {"tampered": "after anchor"})
            with self.assertRaisesRegex(LabelArtifactError, "evidence differs"):
                _verify_result_evidence(
                    evidence_path,
                    report_path=report_path,
                    verified_report=verified_report,
                    model_manifest_path=contract_paths["model"],
                    dataset_manifest_path=contract_paths["dataset"],
                    phase1c_protocol_path=contract_paths["phase1c"],
                    label_protocol_path=contract_paths["labels"],
                    implementation_paths=implementation_paths,
                    uv_lock_path=uv_lock,
                )

    def test_invalid_atomic_candidate_preserves_existing_report(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            destination = root / "label-report.json"
            write_json_atomic(destination, {"previous": "verified"})
            previous = destination.read_bytes()

            with patch(
                "scripts.generate_qwen3_labels.verify_label_report",
                side_effect=LabelArtifactError("synthetic invalid candidate"),
            ), self.assertRaisesRegex(LabelArtifactError, "invalid candidate"):
                _write_verified_report_atomic(
                    destination,
                    {"candidate": "invalid"},
                    model_manifest_path=root / "model.json",
                    dataset_manifest_path=root / "dataset.json",
                    phase1c_protocol_path=root / "phase1c.json",
                    label_protocol_path=root / "labels.json",
                    expected_run_ids=[EXPECTED_SELECTED_IDS[0]],
                )

            self.assertEqual(destination.read_bytes(), previous)
            self.assertEqual(list(root.glob(".*.candidate")), [])

    def test_initial_tokenization_is_sorted_tool_visible_and_deterministic(self) -> None:
        tasks = synthetic_tasks()
        tokenizer = _FakeTokenizer()
        first = tokenize_label_inputs(tokenizer, tasks)
        random.Random(17).shuffle(tasks)
        second = tokenize_label_inputs(_FakeTokenizer(), tasks)

        self.assertEqual(first, second)
        self.assertEqual(
            [item.task_id for item in first.selected], list(EXPECTED_SELECTED_IDS)
        )
        for messages, kwargs in tokenizer.calls:
            self.assertEqual([item["role"] for item in messages], ["system", "user"])
            self.assertEqual(
                [tool["function"]["name"] for tool in kwargs["tools"]],
                ["clear_last_result", "evaluate_expression", "get_last_result"],
            )
            self.assertIs(kwargs["enable_thinking"], False)
            self.assertIs(kwargs["add_generation_prompt"], True)

    def test_initial_token_cap_is_fail_closed(self) -> None:
        with self.assertRaises(LabelInputError):
            tokenize_label_inputs(_FakeTokenizer(extra_tokens=600), synthetic_tasks())

    def test_non_one_attention_mask_and_float_source_id_are_rejected(self) -> None:
        class ZeroMaskTokenizer(_FakeTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                value = super().apply_chat_template(messages, **kwargs)
                value["attention_mask"][-1] = 0
                return value

        with self.assertRaisesRegex(LabelInputError, "only ones"):
            tokenize_label_inputs(ZeroMaskTokenizer(), synthetic_tasks())
        with self.assertRaisesRegex(LabelProtocolError, "invalid requested label IDs"):
            source_semantic_hashes(synthetic_manifest(), [11001.0])

    def test_mps_fallback_guard_runs_before_model_loader(self) -> None:
        loader_called = False

        def loader(*args, **kwargs):
            nonlocal loader_called
            loader_called = True
            raise AssertionError("model loader must not run")

        with TemporaryDirectory() as directory, patch.dict(
            os.environ, {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}
        ), self.assertRaisesRegex(
            LabelGenerationError, "PYTORCH_ENABLE_MPS_FALLBACK"
        ):
            run_qwen_label_generation(
                verified=VerifiedModelSnapshot(
                    source=DEFAULT_SOURCE,
                    file_paths={},
                    snapshot_path=Path(directory),
                    remote_metadata_verified=False,
                ),
                tokenizer=_FakeTokenizer(),
                tasks=(synthetic_tasks()[0],),
                source_semantic_hashes={EXPECTED_SELECTED_IDS[0]: "a" * 64},
                selection=RuntimeSelection(
                    device="mps", dtype="float16", reason="mps_available"
                ),
                model_loader=loader,
                torch_module=object(),
            )
        self.assertFalse(loader_called)

    def test_task_bytes_must_match_the_manifest_semantic_hash_before_load(self) -> None:
        loader_called = False

        def loader(*args, **kwargs):
            nonlocal loader_called
            loader_called = True
            raise AssertionError("model loader must not run")

        with TemporaryDirectory() as directory, self.assertRaisesRegex(
            LabelGenerationError, "semantic hash differs"
        ):
            run_qwen_label_generation(
                verified=VerifiedModelSnapshot(
                    source=DEFAULT_SOURCE,
                    file_paths={},
                    snapshot_path=Path(directory),
                    remote_metadata_verified=False,
                ),
                tokenizer=_FakeTokenizer(),
                tasks=(synthetic_tasks()[0],),
                source_semantic_hashes={EXPECTED_SELECTED_IDS[0]: "a" * 64},
                selection=RuntimeSelection(
                    device="cpu", dtype="float32", reason="mps_not_available"
                ),
                model_loader=loader,
                torch_module=object(),
            )
        self.assertFalse(loader_called)

    def test_duplicate_task_ids_fail_before_model_load(self) -> None:
        loader_called = False
        task = synthetic_tasks()[0]

        def loader(*args, **kwargs):
            nonlocal loader_called
            loader_called = True
            raise AssertionError("model loader must not run")

        with TemporaryDirectory() as directory, self.assertRaisesRegex(
            LabelGenerationError, "unsupported generation task IDs"
        ):
            run_qwen_label_generation(
                verified=VerifiedModelSnapshot(
                    source=DEFAULT_SOURCE,
                    file_paths={},
                    snapshot_path=Path(directory),
                    remote_metadata_verified=False,
                ),
                tokenizer=_FakeTokenizer(),
                tasks=(task, task),
                source_semantic_hashes={task.id: task_sha256(task)},
                selection=RuntimeSelection(
                    device="cpu", dtype="float32", reason="mps_not_available"
                ),
                model_loader=loader,
                torch_module=object(),
            )
        self.assertFalse(loader_called)

    def test_complete_report_round_trip_and_schema_drift_rejection(self) -> None:
        tasks = synthetic_tasks()
        tokenizer = _FakeTokenizer()
        tokenization = tokenize_label_inputs(tokenizer, tasks)
        manifest = synthetic_manifest()

        with TemporaryDirectory() as directory:
            root = Path(directory)
            model_manifest = root / "model.json"
            dataset_manifest = root / "dataset.json"
            phase1c_protocol = root / "phase1c.json"
            label_protocol = root / "labels.json"
            report_path = root / "report.json"
            write_json_atomic(model_manifest, {"synthetic": "model"})
            write_json_atomic(dataset_manifest, manifest)
            write_json_atomic(phase1c_protocol, {"synthetic": "phase1c"})
            protocol = build_label_protocol_config(
                model_manifest_path=model_manifest,
                dataset_manifest_path=dataset_manifest,
                phase1c_protocol_path=phase1c_protocol,
                dataset_manifest=manifest,
                tokenization=tokenization,
            )
            write_json_atomic(label_protocol, protocol)

            initial = {item.task_id: item for item in tokenization.selected}
            semantic = {
                row["id"]: row["semantic_sha256"]
                for row in manifest["selection"]["selected_rows"]
            }
            observations = []
            for index, task in enumerate(tasks):
                text = rf"\boxed{{{task.answer if index < 6 else int(task.answer) + 1}}}"

                def scripted(*args, _task=task, _text=text):
                    summary = initial[_task.id]
                    return GeneratedRound(
                        decoded_text=_text,
                        input_token_count=summary.token_count,
                        input_ids_sha256=summary.input_ids_sha256,
                        generated_token_count=8,
                        generated_token_ids_sha256="d" * 64,
                        finish_reason="eos",
                        cache_returned=True,
                    )

                observations.append(
                    observe_task(
                        task,
                        source_semantic_sha256=semantic[task.id],
                        generate_round=scripted,
                    )
                )

            runtime = RuntimeSelection(
                device="cpu", dtype="float32", reason="mps_not_available"
            )
            run = LabelGenerationRun(
                observations=tuple(observations),
                model_runtime=LabelModelRuntimeSummary(
                    model_class="Qwen3ForCausalLM",
                    runtime_parameter_count=EXPECTED_PARAMETER_COUNT,
                    input_output_embeddings_tied=True,
                    model_memory_footprint_bytes=EXPECTED_PARAMETER_COUNT * 4 + 256,
                    parameter_devices=("cpu",),
                    floating_parameter_dtypes=("float32",),
                    loading_info_counts={
                        "error_msgs": 0,
                        "mismatched_keys": 0,
                        "missing_keys": 0,
                        "unexpected_keys": 0,
                    },
                ),
            )
            report = build_label_report(
                model_manifest_path=model_manifest,
                dataset_manifest_path=dataset_manifest,
                phase1c_protocol_path=phase1c_protocol,
                label_protocol_path=label_protocol,
                dataset_manifest=manifest,
                tokenization=tokenization,
                selection=runtime,
                run=run,
            )
            write_json_atomic(report_path, report)
            verified = verify_label_report(
                report_path,
                model_manifest_path=model_manifest,
                dataset_manifest_path=dataset_manifest,
                phase1c_protocol_path=phase1c_protocol,
                label_protocol_path=label_protocol,
            )
            self.assertEqual(verified["summary"]["task_count"], 12)
            self.assertEqual(verified["summary"]["label_counts"]["tool_not_needed_0"], 6)
            self.assertEqual(verified["summary"]["label_counts"]["tool_needed_1"], 6)

            subset_run = LabelGenerationRun(
                observations=(observations[0],),
                model_runtime=run.model_runtime,
            )
            subset_report = build_label_report(
                model_manifest_path=model_manifest,
                dataset_manifest_path=dataset_manifest,
                phase1c_protocol_path=phase1c_protocol,
                label_protocol_path=label_protocol,
                dataset_manifest=manifest,
                tokenization=tokenization,
                selection=runtime,
                run=subset_run,
            )
            write_json_atomic(report_path, subset_report)
            verify_label_report(
                report_path,
                model_manifest_path=model_manifest,
                dataset_manifest_path=dataset_manifest,
                phase1c_protocol_path=phase1c_protocol,
                label_protocol_path=label_protocol,
                expected_run_ids=(EXPECTED_SELECTED_IDS[0],),
            )

            drifted = deepcopy(report)
            drifted["observations"][0]["derived_tool_necessary"] = 1
            write_json_atomic(report_path, drifted)
            with self.assertRaises(LabelArtifactError):
                verify_label_report(
                    report_path,
                    model_manifest_path=model_manifest,
                    dataset_manifest_path=dataset_manifest,
                    phase1c_protocol_path=phase1c_protocol,
                    label_protocol_path=label_protocol,
                )

            wrong_type = deepcopy(report)
            wrong_type["observations"][0]["rounds"][0]["input_ids_sha256"] = int(
                "1" * 64
            )
            write_json_atomic(report_path, wrong_type)
            with self.assertRaises(LabelArtifactError):
                verify_label_report(
                    report_path,
                    model_manifest_path=model_manifest,
                    dataset_manifest_path=dataset_manifest,
                    phase1c_protocol_path=phase1c_protocol,
                    label_protocol_path=label_protocol,
                )

            bool_as_integer = deepcopy(report)
            bool_as_integer["report_version"] = True
            write_json_atomic(report_path, bool_as_integer)
            with self.assertRaises(LabelArtifactError):
                verify_label_report(
                    report_path,
                    model_manifest_path=model_manifest,
                    dataset_manifest_path=dataset_manifest,
                    phase1c_protocol_path=phase1c_protocol,
                    label_protocol_path=label_protocol,
                )

            impossible_transition = deepcopy(report)
            second_final = deepcopy(impossible_transition["observations"][0]["rounds"][0])
            second_final["round_index"] = 2
            impossible_transition["observations"][0]["rounds"].append(second_final)
            write_json_atomic(report_path, impossible_transition)
            with self.assertRaises(LabelArtifactError):
                verify_label_report(
                    report_path,
                    model_manifest_path=model_manifest,
                    dataset_manifest_path=dataset_manifest,
                    phase1c_protocol_path=phase1c_protocol,
                    label_protocol_path=label_protocol,
                )

            premature_retryable = deepcopy(report)
            first = premature_retryable["observations"][0]
            first["status"] = "unresolved"
            first["derived_tool_necessary"] = None
            first["terminal_reason"] = "missing_box"
            first["rounds"][0]["parse_kind"] = "format_failure"
            first["rounds"][0]["reason_code"] = "missing_box"
            first["format_failures"] = 1
            write_json_atomic(report_path, premature_retryable)
            with self.assertRaisesRegex(LabelArtifactError, "retry budget"):
                verify_label_report(
                    report_path,
                    model_manifest_path=model_manifest,
                    dataset_manifest_path=dataset_manifest,
                    phase1c_protocol_path=phase1c_protocol,
                    label_protocol_path=label_protocol,
                )


if __name__ == "__main__":
    unittest.main()
