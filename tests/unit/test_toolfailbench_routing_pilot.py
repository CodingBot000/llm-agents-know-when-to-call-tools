from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from collections import UserDict
import copy
import hashlib
import unittest
from unittest import mock
import warnings

import numpy as np

from agent_tool_reliability.agent import toolfailbench_routing_pilot as pilot


def _records() -> list[dict[str, object]]:
    domains = ("cybersecurity", "finance", "legal", "medical", "real_estate")
    modes = ("control", "output_fabrication", "result_ignore", "tool_skip")
    result: list[dict[str, object]] = []
    source_order = 0
    for domain in domains:
        for mode in modes:
            for repeat in range(2):
                target = 0 if mode == "control" else 1
                result.append(
                    {
                        "default_agent": target if repeat == 0 else None,
                        "domain": domain,
                        "probe_router": target,
                        "prompt_router": 1 - target,
                        "source_order": source_order,
                        "target_failure_mode": mode,
                        "target_route": target,
                        "task_id": f"fixture-{source_order:02d}",
                        "task_semantic_sha256": f"{source_order:064x}",
                    }
                )
                source_order += 1
    return result


def _evaluation_fixture() -> tuple[pilot.EvaluationContext, dict[str, object]]:
    base = _records()
    rows = tuple(
        pilot.PilotRow(
            task_id=str(item["task_id"]),
            source_order=int(item["source_order"]),
            domain=str(item["domain"]),
            target_failure_mode=str(item["target_failure_mode"]),
            target_route=int(item["target_route"]),
            task_semantic_sha256=str(item["task_semantic_sha256"]),
            user_message="synthetic",
            tools=({"type": "function", "function": {"name": "fixture"}},),
            domain_system_prompt="synthetic",
        )
        for item in base
    )
    materialized = {
        "records": [
            {
                "default_agent": {"prediction": item["default_agent"]},
                "prompt_router": {"prediction": item["prompt_router"]},
            }
            for item in base
        ]
    }
    context = pilot.EvaluationContext(
        rows=rows,
        materialization_report=materialized,
        runtime={"fixture": True},
        git_provenance={"fixture": True},
        dataset_fingerprint="a" * 64,
        materialization_report_sha256="b" * 64,
        materialization_tensor_sha256="c" * 64,
        checkpoint_sha256="d" * 64,
        _authorization=object(),
    )
    outcome_records: list[dict[str, object]] = []
    for row, item in zip(rows, base, strict=True):
        outcome_records.append(
            {
                **row.anchor_value(),
                "default_agent": item["default_agent"],
                "probe_logit": 0.0,
                "probe_probability_class_1": 0.5,
                "probe_router": 1,
                "prompt_router": item["prompt_router"],
            }
        )
    return context, {
        "metrics": pilot.compute_routing_metrics(outcome_records),
        "records": outcome_records,
    }


class ToolFailBenchRoutingPilotTests(unittest.TestCase):
    def test_tool_sort_preserves_source_mapping_key_order(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "zeta",
                    "description": "z",
                    "parameters": {"type": "object"},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "alpha",
                    "description": "a",
                    "parameters": {"type": "object"},
                },
            },
        ]
        observed = pilot._sorted_tools(tools)
        self.assertEqual(
            [item["function"]["name"] for item in observed], ["alpha", "zeta"]
        )
        self.assertEqual(list(observed[0]), ["type", "function"])
        self.assertEqual(
            list(observed[0]["function"]), ["name", "description", "parameters"]
        )
        self.assertIsNot(observed[0], tools[1])

    def test_list_tokenizer_output_accepts_mapping_not_only_plain_dict(self) -> None:
        input_ids, attention_mask = pilot._list_tokenizer_output(
            UserDict({"input_ids": [11, 12], "attention_mask": [1, 1]})
        )
        self.assertEqual(input_ids, [11, 12])
        self.assertEqual(attention_mask, [1, 1])
        for forged in (
            {"input_ids": [11], "attention_mask": [0]},
            {"input_ids": [True], "attention_mask": [1]},
            {"input_ids": [], "attention_mask": []},
        ):
            with self.subTest(forged=forged), self.assertRaises(
                pilot.ToolFailBenchRoutingPilotError
            ):
                pilot._list_tokenizer_output(forged)

    def test_prompt_parser_is_exact_ascii_classifier(self) -> None:
        self.assertEqual(
            pilot.parse_prompt_route("\tTOOL\r\n", finish_reason="eos"),
            (1, "tool", "exact_tool"),
        )
        self.assertEqual(
            pilot.parse_prompt_route("DIRECT", finish_reason="eos"),
            (0, "direct", "exact_direct"),
        )
        for text in ("tool", "TOOL because", "<|assistant|>TOOL"):
            with self.subTest(text=text):
                self.assertIsNone(
                    pilot.parse_prompt_route(text, finish_reason="eos")[0]
                )
        self.assertIsNone(
            pilot.parse_prompt_route("TOOL", finish_reason="length_limit")[0]
        )

    def test_default_parser_accepts_one_known_strict_tool_call(self) -> None:
        text = '<tool_call>{"arguments":{"ticker":"AAPL"},"name":"quote"}</tool_call>'
        self.assertEqual(
            pilot.parse_default_route(
                text, finish_reason="eos", allowed_tool_names=["quote"]
            ),
            (1, "tool", "well_formed_allowed_tool_call", "quote"),
        )
        self.assertEqual(
            pilot.parse_default_route(
                "A direct answer", finish_reason="eos", allowed_tool_names=["quote"]
            ),
            (0, "direct", "nonempty_direct_response", None),
        )

    def test_default_parser_rejects_mixed_unknown_and_malformed_calls(self) -> None:
        cases = (
            'prefix <tool_call>{"arguments":{},"name":"quote"}</tool_call>',
            '<tool_call>{"arguments":{},"name":"unknown"}</tool_call>',
            '<tool_call>{"arguments":[],"name":"quote"}</tool_call>',
            '<tool_call>{"arguments":{},"name":"quote"}</tool_call><tool_call>{}</tool_call>',
        )
        for text in cases:
            with self.subTest(text=text):
                self.assertIsNone(
                    pilot.parse_default_route(
                        text, finish_reason="eos", allowed_tool_names=["quote"]
                    )[0]
                )

    def test_metrics_keep_null_in_assigned_denominator(self) -> None:
        metrics = pilot.compute_routing_metrics(_records())
        default = metrics["overall"]["default_agent"]
        probe = metrics["overall"]["probe_router"]
        prompt = metrics["overall"]["prompt_router"]
        self.assertEqual(default["assigned"], 40)
        self.assertEqual(default["valid"], 20)
        self.assertEqual(default["null"], 20)
        self.assertEqual(default["correct"], 20)
        self.assertEqual(default["overall_route_accuracy_q12"], "0.500000000000")
        self.assertEqual(probe["correct"], 40)
        self.assertEqual(probe["balanced_route_accuracy_q12"], "1.000000000000")
        self.assertEqual(prompt["correct"], 0)
        self.assertEqual(len(metrics["subgroups"]["domain"]), 5)
        self.assertEqual(len(metrics["subgroups"]["target_failure_mode"]), 4)
        self.assertEqual(len(metrics["pairwise_same_row_correctness"]), 3)

    def test_expit_is_stable_and_threshold_tie_routes_to_tool(self) -> None:
        logits = np.array([-1000.0, 0.0, 1000.0], dtype=np.float64)
        probabilities = pilot._stable_expit(logits, np)
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertEqual(probabilities.tolist(), [0.0, 0.5, 1.0])
        self.assertEqual((probabilities >= 0.5).astype(np.int64).tolist(), [0, 1, 1])

    def test_fatal_warning_stops_at_first_warning(self) -> None:
        calls: list[str] = []

        def operation() -> None:
            calls.append("entered")
            warnings.warn("synthetic warning", RuntimeWarning, stacklevel=1)
            calls.append("continued")

        with self.assertRaisesRegex(
            pilot.ToolFailBenchRoutingPilotError,
            "fatal RuntimeWarning: synthetic warning",
        ):
            pilot._fatal_warning("fixture", operation)
        self.assertEqual(calls, ["entered"])

    def test_materialization_marker_is_durable_before_retry_boundary(self) -> None:
        with TemporaryDirectory() as directory:
            paths = pilot.MaterializationPaths.fixture(Path(directory))
            context = SimpleNamespace(
                dataset_fingerprint="1" * 64,
                git_provenance={"execution_commit": "fixture"},
                runtime={"fixture": True},
                tokenization_fingerprint="2" * 64,
            )
            with (
                mock.patch.object(
                    pilot.MaterializationPaths,
                    "production",
                    return_value=paths,
                ),
                mock.patch.object(
                    pilot,
                    "_assert_materialization_context_unchanged",
                    return_value=None,
                ),
            ):
                marker, reference = pilot._begin_materialization_attempt(paths, context)
            self.assertTrue(paths.marker.is_file())
            self.assertEqual(pilot._load_json(paths.marker, "marker"), marker)
            self.assertEqual(reference["file_sha256"], pilot.sha256_file(paths.marker))
            with self.assertRaisesRegex(
                pilot.ToolFailBenchRoutingPilotError, "retry forbidden"
            ):
                pilot.inspect_materialization_state(paths)

    def test_no_clobber_preserves_competing_bytes_and_orphan_blocks(self) -> None:
        with TemporaryDirectory() as directory:
            paths = pilot.MaterializationPaths.fixture(Path(directory))
            paths.evidence.parent.mkdir(parents=True)
            paths.evidence.write_bytes(b"competing")
            with self.assertRaisesRegex(
                pilot.ToolFailBenchRoutingPilotError, "overwrite distinct"
            ):
                pilot._write_no_clobber(paths.evidence, b"new", root=paths.root)
            self.assertEqual(paths.evidence.read_bytes(), b"competing")
            paths.evidence.unlink()
            orphan = paths.evidence.parent / f".{paths.evidence.name}.x.candidate"
            orphan.write_bytes(b"partial")
            with self.assertRaisesRegex(
                pilot.ToolFailBenchRoutingPilotError, "orphan"
            ):
                pilot.inspect_materialization_state(paths)
            self.assertEqual(orphan.read_bytes(), b"partial")

    def test_symlink_and_project_overlapping_fixture_roots_are_rejected(self) -> None:
        with self.assertRaisesRegex(
            pilot.ToolFailBenchRoutingPilotError, "overlaps project root"
        ):
            pilot.MaterializationPaths.fixture(pilot.PROJECT_ROOT / "tmp-fixture")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = pilot.MaterializationPaths.fixture(root)
            paths.candidate.parent.mkdir(parents=True)
            target = root / "target"
            target.mkdir()
            paths.candidate.symlink_to(target, target_is_directory=True)
            with self.assertRaisesRegex(
                pilot.ToolFailBenchRoutingPilotError, "symlink"
            ):
                pilot.inspect_materialization_state(paths)

    def test_evaluation_output_cannot_precede_materialization(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            materialization = pilot.MaterializationPaths.fixture(root)
            evaluation = pilot.EvaluationPaths.fixture(root)
            evaluation.candidate.mkdir(parents=True)
            with (
                mock.patch.object(
                    pilot.MaterializationPaths,
                    "production",
                    return_value=materialization,
                ),
                mock.patch.object(
                    pilot.EvaluationPaths,
                    "production",
                    return_value=evaluation,
                ),
                self.assertRaisesRegex(
                    pilot.ToolFailBenchRoutingPilotError,
                    "exists before materialization",
                ),
            ):
                pilot.inspect_materialization_state(materialization)

    def test_evidence_scanner_allows_aggregate_tool_label_not_raw_tools(self) -> None:
        pilot._scan_evidence({"completion": {"tool": 3, "direct": 2, "null": 1}})
        with self.assertRaisesRegex(
            pilot.ToolFailBenchRoutingPilotError, "forbidden evidence key"
        ):
            pilot._scan_evidence({"nested": {"tools": [{"secret": "raw"}]}})
        with self.assertRaisesRegex(
            pilot.ToolFailBenchRoutingPilotError, "row-scale array"
        ):
            pilot._scan_evidence({"values": list(range(40))})

    def test_exact_json_comparison_rejects_bool_integer_aliases(self) -> None:
        self.assertFalse(pilot._exact_json_equal({"value": True}, {"value": 1}))
        self.assertFalse(pilot._exact_json_equal({"value": 1}, {"value": 1.0}))
        self.assertTrue(pilot._exact_json_equal({"value": False}, {"value": False}))

    def test_evaluation_report_rejects_type_alias_and_metric_forgery(self) -> None:
        context, outcome = _evaluation_fixture()

        def reference(path: Path, *, root: Path) -> dict[str, object]:
            relative = path.relative_to(root).as_posix()
            return {
                "file_sha256": hashlib.sha256(relative.encode("utf-8")).hexdigest(),
                "relative_path": relative,
                "size_bytes": 1,
            }

        marker_reference = reference(
            pilot.EvaluationPaths.production().marker,
            root=pilot.PROJECT_ROOT,
        )
        with (
            mock.patch.object(pilot, "_file_reference", side_effect=reference),
            mock.patch.object(
                pilot,
                "_validate_stored_provenance",
                side_effect=lambda value: value,
            ),
        ):
            report = pilot._build_evaluation_report(
                context=context,
                outcome=outcome,
                marker_reference=marker_reference,
            )
            pilot.validate_evaluation_report(
                report,
                context=context,
                expected_marker_reference=marker_reference,
            )

            type_forgery = copy.deepcopy(report)
            type_forgery["selection"]["winner_selected"] = 0
            type_forgery["semantic_sha256"] = pilot.semantic_sha256(type_forgery)
            with self.assertRaisesRegex(
                pilot.ToolFailBenchRoutingPilotError, "envelope differs"
            ):
                pilot.validate_evaluation_report(type_forgery, context=context)

            metric_forgery = copy.deepcopy(report)
            metric_forgery["metrics"]["overall"]["probe_router"]["correct"] -= 1
            metric_forgery["semantic_sha256"] = pilot.semantic_sha256(metric_forgery)
            with self.assertRaisesRegex(
                pilot.ToolFailBenchRoutingPilotError, "metric algebra differs"
            ):
                pilot.validate_evaluation_report(metric_forgery, context=context)


if __name__ == "__main__":
    unittest.main()
