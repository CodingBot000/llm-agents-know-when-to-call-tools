from __future__ import annotations

import copy
from collections import UserDict
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent_tool_reliability.agent import prompt_router as router
from agent_tool_reliability.agent.prompt_router import (
    ATTEMPT_NAME,
    BaselineRow,
    PromptRouterError,
    PromptRouterPaths,
    RouterObservation,
    TokenizedRouterInput,
    PromptRouterContext,
    build_evidence,
    build_report,
    compute_metrics,
    parse_router_response,
    run_fixture_transaction,
    validate_report,
)
from agent_tool_reliability.datasets.when2tool import When2ToolTask


def _row(task_id: int, label: int | None, *, group: str = "A") -> BaselineRow:
    return BaselineRow(
        task_id=task_id,
        category=f"category-{group}",
        environment=f"environment-{group}",
        difficulty="easy" if group == "A" else "hard",
        source_semantic_sha256=f"{task_id:064x}",
        label=label,
    )


def _input(task_id: int) -> TokenizedRouterInput:
    return TokenizedRouterInput(task_id, 3, f"{task_id + 10:064x}")


def _observation(task_id: int, prediction: int | None) -> RouterObservation:
    if prediction == 1:
        kind, reason, tool = "tool", "exact_tool_token", None
    elif prediction == 0:
        kind, reason, tool = "direct", "exact_direct_token", None
    else:
        kind, reason, tool = "null", "length_limit", None
    return RouterObservation(
        task_id=task_id,
        prediction=prediction,
        parse_kind=kind,
        reason_code=reason,
        selected_tool=tool,
        finish_reason="length_limit" if prediction is None else "eos",
        input_token_count=3,
        input_ids_sha256=f"{task_id + 10:064x}",
        generated_token_count=2,
        generated_token_ids_sha256=f"{task_id + 20:064x}",
        generation_seconds=0.01,
    )


def _model_runtime() -> dict[str, object]:
    return {
        "attention_implementation": "eager",
        "base_model_class": None,
        "checkpoint_load_seconds": 1.0,
        "device_transfer_seconds": 0.5,
        "floating_parameter_dtypes": ["float16"],
        "input_output_embeddings_tied": True,
        "loading_info_counts": {
            "error_msgs": 0,
            "mismatched_keys": 0,
            "missing_keys": 0,
            "unexpected_keys": 0,
        },
        "model_class": router.EXPECTED_MODEL_CLASS,
        "model_memory_footprint_bytes": router.EXPECTED_PARAMETER_COUNT * 2 + 256,
        "parameter_devices": ["mps"],
        "runtime_parameter_count": router.EXPECTED_PARAMETER_COUNT,
        "silent_device_fallback": False,
    }


class PromptRouterParserTests(unittest.TestCase):
    def test_prompt_messages_are_exact_and_tools_are_canonical_json(self) -> None:
        task = When2ToolTask(
            id=1,
            difficulty="easy",
            multi_step=False,
            instruction="fixture request",
            env_name="FixtureEnv",
            tools=("z", "a"),
            parameters={},
            answer="1",
            steps=(),
            tags=(),
        )
        schemas = [
            {"name": "a", "parameters": {"type": "object"}},
            {"name": "z", "parameters": {"type": "object"}},
        ]
        with (
            patch.object(router.prompt_protocol, "validate_materialization_task"),
            patch.object(router.prompt_protocol, "task_tool_schemas", return_value=schemas),
        ):
            messages = router.build_prompt_messages(task)
        self.assertEqual([item["role"] for item in messages], ["system", "user"])
        self.assertEqual(messages[0]["content"], router.SYSTEM_PROMPT)
        expected_tools = router.canonical_json_bytes(schemas).decode("utf-8")
        self.assertEqual(
            messages[1]["content"],
            router.USER_PROMPT_TEMPLATE.format(
                tools_json=expected_tools,
                instruction="fixture request",
            ),
        )

    def test_huggingface_mapping_tokenizer_output_is_accepted(self) -> None:
        task = When2ToolTask(
            id=1,
            difficulty="easy",
            multi_step=False,
            instruction="fixture",
            env_name="FixtureEnv",
            tools=("factorial",),
            parameters={},
            answer="1",
            steps=(),
            tags=(),
        )

        class Tokenizer:
            def apply_chat_template(self, *args, **kwargs):
                if "tools" in kwargs:
                    raise AssertionError("prompt router must not pass native tools argument")
                return UserDict({"input_ids": [1, 2], "attention_mask": [1, 1]})

        with patch.object(router, "build_prompt_messages", return_value=[]):
            result = router._tokenize_router_inputs(Tokenizer(), (task,))
        self.assertEqual((result[0].task_id, result[0].input_token_count), (1, 2))

    def test_exact_tool_and_direct_with_ascii_outer_whitespace(self) -> None:
        direct = parse_router_response(" \tDIRECT\r\n", finish_reason="eos")
        self.assertEqual(
            (direct.prediction, direct.parse_kind, direct.reason_code, direct.selected_tool),
            (0, "direct", "exact_direct_token", None),
        )
        tool = parse_router_response("\nTOOL ", finish_reason="eos")
        self.assertEqual(
            (tool.prediction, tool.parse_kind, tool.reason_code, tool.selected_tool),
            (1, "tool", "exact_tool_token", None),
        )

    def test_length_limit_empty_and_stop_are_null(self) -> None:
        for finish, reason in (
            ("length_limit", "length_limit"),
            ("empty", "empty"),
            ("stopped", "unexpected_stop"),
        ):
            parsed = parse_router_response("text", finish_reason=finish)
            self.assertIsNone(parsed.prediction)
            self.assertEqual(parsed.reason_code, reason)

    def test_noncanonical_case_punctuation_explanation_and_tool_call_are_null(self) -> None:
        examples = (
            "tool",
            "TOOL.",
            "I choose DIRECT",
            '<tool_call>{"name":"factorial","arguments":{}}</tool_call>',
        )
        for text in examples:
            parsed = parse_router_response(text, finish_reason="eos")
            self.assertIsNone(parsed.prediction, text)
            self.assertEqual(parsed.reason_code, "noncanonical_output")

    def test_control_token_and_non_ascii_whitespace_are_null(self) -> None:
        control = parse_router_response("<|assistant|>DIRECT", finish_reason="eos")
        self.assertEqual(control.reason_code, "internal_control_token")
        non_ascii = parse_router_response("\u00a0DIRECT\u00a0", finish_reason="eos")
        self.assertEqual(non_ascii.reason_code, "noncanonical_output")


class PromptRouterMetricTests(unittest.TestCase):
    def test_confusion_metrics_and_baselines(self) -> None:
        rows = (_row(1, 0), _row(2, 0), _row(3, 1), _row(4, 1))
        observations = tuple(
            _observation(task_id, prediction)
            for task_id, prediction in ((1, 0), (2, 1), (3, 0), (4, 1))
        )
        overall = compute_metrics(rows, observations)["overall"]
        self.assertEqual(overall["confusion_tn_fp_fn_tp"], [1, 1, 1, 1])
        self.assertEqual(overall["accuracy"], 0.5)
        self.assertEqual(overall["balanced_accuracy"], 0.5)
        self.assertEqual(overall["tool_route_rate"], 0.5)
        self.assertEqual(overall["majority_class_accuracy_baseline"], 0.5)

    def test_label_and_router_null_are_excluded_but_covered(self) -> None:
        rows = (_row(1, 0), _row(2, 1), _row(3, None))
        observations = (_observation(1, 0), _observation(2, None), _observation(3, 1))
        overall = compute_metrics(rows, observations)["overall"]
        self.assertEqual(overall["assigned_count"], 3)
        self.assertEqual(overall["label_binary_count"], 2)
        self.assertEqual(overall["router_decision_count"], 2)
        self.assertEqual(overall["evaluable_count"], 1)
        self.assertEqual(overall["evaluable_coverage"], 1 / 3)

    def test_subgroup_inventory_is_sorted_and_counted(self) -> None:
        rows = (_row(1, 0, group="B"), _row(2, 1, group="A"))
        observations = (_observation(1, 0), _observation(2, 1))
        groups = compute_metrics(rows, observations)["subgroups"]["environment"]
        self.assertEqual([item["value"] for item in groups], ["environment-A", "environment-B"])
        self.assertEqual([item["metrics"]["assigned_count"] for item in groups], [1, 1])


class PromptRouterTransactionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = (_row(1, 0), _row(2, 1))
        self.inputs = (_input(1), _input(2))
        self.observations = (_observation(1, 0), _observation(2, 1))

    def test_marker_exists_before_factory_and_second_run_skips(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = PromptRouterPaths.fixture(Path(directory))
            calls = 0

            def factory(marker: Path):
                nonlocal calls
                calls += 1
                self.assertTrue(marker.is_file())
                self.assertEqual(marker.name, ATTEMPT_NAME)
                return self.observations

            first = run_fixture_transaction(
                paths=paths,
                rows=self.rows,
                inputs=self.inputs,
                observations_factory=factory,
            )
            second = run_fixture_transaction(
                paths=paths,
                rows=self.rows,
                inputs=self.inputs,
                observations_factory=factory,
            )
            self.assertEqual((first.action, second.action, calls), ("run", "skip", 1))
            self.assertFalse(paths.candidate.exists())
            self.assertTrue((paths.final / "result.v1.json").is_file())
            self.assertTrue(paths.evidence.is_file())

    def test_crash_preserves_candidate_and_blocks_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = PromptRouterPaths.fixture(Path(directory))

            def crash(marker: Path):
                self.assertTrue(marker.is_file())
                raise RuntimeError("injected crash")

            with self.assertRaisesRegex(RuntimeError, "injected crash"):
                run_fixture_transaction(
                    paths=paths,
                    rows=self.rows,
                    inputs=self.inputs,
                    observations_factory=crash,
                )
            self.assertTrue((paths.candidate / ATTEMPT_NAME).is_file())
            with self.assertRaisesRegex(PromptRouterError, "retry is forbidden"):
                run_fixture_transaction(
                    paths=paths,
                    rows=self.rows,
                    inputs=self.inputs,
                    observations_factory=lambda _: self.observations,
                )

    def test_final_without_evidence_recovers_without_factory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = PromptRouterPaths.fixture(Path(directory))
            run_fixture_transaction(
                paths=paths,
                rows=self.rows,
                inputs=self.inputs,
                observations_factory=lambda _: self.observations,
            )
            paths.evidence.unlink()
            called = False

            def forbidden(_: Path):
                nonlocal called
                called = True
                raise AssertionError("factory must not run")

            summary = run_fixture_transaction(
                paths=paths,
                rows=self.rows,
                inputs=self.inputs,
                observations_factory=forbidden,
            )
            self.assertEqual(summary.action, "finalize-evidence")
            self.assertFalse(called)
            self.assertTrue(paths.evidence.is_file())

    def test_synthetic_project_namespace_is_rejected_before_write(self) -> None:
        from agent_tool_reliability.agent.prompt_router import PROJECT_ROOT

        paths = PromptRouterPaths.fixture(PROJECT_ROOT / "experiments/local/forbidden")
        with self.assertRaisesRegex(PromptRouterError, "project namespace"):
            run_fixture_transaction(
                paths=paths,
                rows=self.rows,
                inputs=self.inputs,
                observations_factory=lambda _: self.observations,
            )
        self.assertFalse(paths.candidate.exists())

    def test_tracked_evidence_contains_no_per_row_or_raw_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = PromptRouterPaths.fixture(root)
            report = build_report(
                rows=self.rows,
                inputs=self.inputs,
                observations=self.observations,
                runtime={"fixture": True},
                model_runtime={"fixture": True},
                git_provenance={"fixture": True},
                dataset_fingerprint="f" * 64,
            )
            paths.final.mkdir(parents=True)
            report_path = paths.final / "result.v1.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            evidence = build_evidence(report, report_path, root)
            encoded = json.dumps(evidence, sort_keys=True)
            for forbidden in (
                '"records"', '"task_id"', '"instructions"', '"answers"',
                '"decoded_output"', '"arguments"',
            ):
                self.assertNotIn(forbidden, encoded)

    def test_report_rejects_runtime_tool_and_finish_semantic_tampering(self) -> None:
        runtime = {"fixture": True}
        report = build_report(
            rows=self.rows,
            inputs=self.inputs,
            observations=self.observations,
            runtime=runtime,
            model_runtime=_model_runtime(),
            git_provenance={"fixture": True},
            dataset_fingerprint="f" * 64,
        )
        validate_kwargs = {
            "rows": self.rows,
            "inputs": self.inputs,
            "dataset_fingerprint": "f" * 64,
            "expected_runtime": runtime,
        }
        with patch.object(router, "_validate_stored_provenance"):
            validate_report(report, **validate_kwargs)
            mutations = (
                ("tool", lambda value: value["records"][1].__setitem__("selected_tool", "RAW SECRET")),
                ("finish", lambda value: value["records"][1].__setitem__("finish_reason", "stopped")),
                ("runtime", lambda value: value.__setitem__("runtime", {"fixture": False})),
                ("persistence", lambda value: value["persistence"].__setitem__("decoded_outputs_persisted", True)),
            )
            for label, mutate in mutations:
                with self.subTest(label=label):
                    forged = copy.deepcopy(report)
                    mutate(forged)
                    forged["semantic_sha256"] = router.semantic_sha256(forged)
                    with self.assertRaises(PromptRouterError):
                        validate_report(forged, **validate_kwargs)

    def test_production_authorization_binds_original_in_memory_dataset(self) -> None:
        task = When2ToolTask(
            id=1,
            difficulty="easy",
            multi_step=False,
            instruction="fixture",
            env_name="FixtureEnv",
            tools=("factorial",),
            parameters={},
            answer="1",
            steps=(),
            tags=(),
        )
        tasks = (task,)
        rows = (self.rows[0],)
        inputs = (self.inputs[0],)
        tokenizer = object()
        verified_model = object()
        fingerprint = router._dataset_fingerprint(rows)
        authorization = router._ProductionAuthorization(
            tasks_object_id=id(tasks),
            rows_object_id=id(rows),
            inputs_object_id=id(inputs),
            tokenizer_object_id=id(tokenizer),
            verified_model_object_id=id(verified_model),
            tasks_sha256=router._tasks_fingerprint(tasks),
            dataset_fingerprint_sha256=fingerprint,
            tokenized_inputs_sha256=router._tokenized_inputs_fingerprint(inputs),
        )
        context = PromptRouterContext(
            root=router.PROJECT_ROOT,
            tasks=tasks,
            rows=rows,
            tokenized_inputs=inputs,
            tokenizer=tokenizer,
            verified_model=verified_model,
            runtime={"fixture": True},
            git_provenance={"fixture": True},
            dataset_fingerprint=fingerprint,
            _authorization=authorization,
        )
        with (
            patch.object(router, "_validate_stored_provenance"),
            patch.object(router, "_runtime_identity", return_value={"fixture": True}),
            patch.object(router, "verify_contract"),
        ):
            router._assert_context_unchanged(context)
            forged_rows = (replace(rows[0], label=1),)
            forged = replace(
                context,
                rows=forged_rows,
                dataset_fingerprint=router._dataset_fingerprint(forged_rows),
            )
            with self.assertRaisesRegex(PromptRouterError, "fingerprint changed"):
                router._assert_context_unchanged(forged)


if __name__ == "__main__":
    unittest.main()
