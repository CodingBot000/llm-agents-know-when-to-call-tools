from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest import mock
import warnings

import torch
from safetensors.torch import save

from agent_tool_reliability.agent import toolfailbench_risk_aware_holdout as holdout


def _metric_records() -> list[dict[str, object]]:
    return [
        {
            "default_agent": None,
            "domain": "a",
            "probe_router": 0,
            "prompt_router": 1,
            "risk_aware_router": 0,
            "risk_reason": "low_probability_direct",
            "target_failure_mode": "control",
            "target_route": 0,
        },
        {
            "default_agent": 0,
            "domain": "a",
            "probe_router": 0,
            "prompt_router": None,
            "risk_aware_router": 1,
            "risk_reason": "uncertainty_prompt_null_fail_safe",
            "target_failure_mode": "tool_skip",
            "target_route": 1,
        },
        {
            "default_agent": 0,
            "domain": "b",
            "probe_router": 1,
            "prompt_router": 0,
            "risk_aware_router": 0,
            "risk_reason": "uncertainty_prompt_secondary",
            "target_failure_mode": "tool_skip",
            "target_route": 1,
        },
        {
            "default_agent": 1,
            "domain": "b",
            "probe_router": 1,
            "prompt_router": 1,
            "risk_aware_router": 1,
            "risk_reason": "high_probability_tool",
            "target_failure_mode": "tool_skip",
            "target_route": 1,
        },
    ]


class ToolFailBenchRiskAwareHoldoutRunnerTests(unittest.TestCase):
    def test_shard_plan_is_exact_domain_mode_product(self) -> None:
        slugs = holdout.shard_slugs()
        self.assertEqual(len(slugs), 20)
        self.assertEqual(slugs[0], "cybersecurity__control")
        self.assertEqual(slugs[-1], "real_estate__tool_skip")
        self.assertEqual(
            sum(
                holdout.holdout_contract.EXPECTED_CELL_COUNTS[slug.replace("__", "|")]
                for slug in slugs
            ),
            959,
        )

    def test_metrics_include_null_as_incorrect_and_fixed_cost(self) -> None:
        metrics = holdout.compute_routing_metrics(_metric_records())
        default = metrics["overall"]["default_agent"]
        risk = metrics["overall"]["risk_aware_router"]
        self.assertEqual(default["assigned"], 4)
        self.assertEqual(default["null"], 1)
        self.assertEqual(default["correct"], 1)
        self.assertEqual(default["overall_route_accuracy_q12"], "0.250000000000")
        self.assertEqual(risk["false_negative"], 1)
        self.assertEqual(risk["false_positive"], 0)
        self.assertEqual(risk["risk_cost_numerator"], 4)
        self.assertEqual(risk["risk_cost_per_assigned_q12"], "1.000000000000")

    def test_risk_record_uses_inclusive_boundaries_and_null_fail_safe(self) -> None:
        row = SimpleNamespace(
            anchor_value=lambda: {
                "domain": "fixture",
                "source_order": 1,
                "target_failure_mode": "tool_skip",
                "target_route": 1,
                "task_id": "fixture",
                "task_semantic_sha256": "a" * 64,
            }
        )
        base = {
            **row.anchor_value(),
            "default_agent": None,
            "probe_logit": 0.0,
            "probe_probability_class_1": 0.2,
            "probe_router": 0,
            "prompt_router": 1,
            "risk_aware_router": 0,
            "risk_reason": "low_probability_direct",
        }
        holdout._validate_evaluation_record(base, row)
        high = {**base, "probe_probability_class_1": 0.8, "probe_router": 1,
                "risk_aware_router": 1, "risk_reason": "high_probability_tool"}
        holdout._validate_evaluation_record(high, row)
        null = {**base, "probe_probability_class_1": 0.5, "probe_router": 1,
                "prompt_router": None, "risk_aware_router": 1,
                "risk_reason": "uncertainty_prompt_null_fail_safe"}
        holdout._validate_evaluation_record(null, row)
        forged = {**null, "risk_aware_router": 0}
        with self.assertRaisesRegex(holdout.ToolFailBenchRiskAwareHoldoutError, "risk policy"):
            holdout._validate_evaluation_record(forged, row)

    def test_metric_types_reject_bool_integer_alias(self) -> None:
        forged = copy.deepcopy(_metric_records())
        forged[0]["probe_router"] = True
        with self.assertRaisesRegex(
            holdout.ToolFailBenchRiskAwareHoldoutError, "route differs"
        ):
            holdout.compute_routing_metrics(forged)

    def test_tracked_scanner_rejects_raw_and_row_scale_values(self) -> None:
        holdout._scan_tracked({"aggregate": {"correct": 3}})
        with self.assertRaisesRegex(
            holdout.ToolFailBenchRiskAwareHoldoutError, "raw key"
        ):
            holdout._scan_tracked({"nested": {"predictions": [1]}})
        with self.assertRaisesRegex(
            holdout.ToolFailBenchRiskAwareHoldoutError, "row-scale"
        ):
            holdout._scan_tracked({"aggregate": list(range(959))})

    def test_fatal_warning_stops_at_first_warning(self) -> None:
        calls: list[str] = []

        def operation() -> None:
            calls.append("entered")
            warnings.warn("synthetic", RuntimeWarning, stacklevel=1)
            calls.append("continued")

        with self.assertRaisesRegex(
            holdout.ToolFailBenchRiskAwareHoldoutError,
            "fatal RuntimeWarning: synthetic",
        ):
            holdout._fatal_warning("fixture", operation)
        self.assertEqual(calls, ["entered"])

    def test_shard_marker_is_durable_and_candidate_blocks_retry(self) -> None:
        with TemporaryDirectory() as directory:
            paths = holdout.ShardPaths.fixture(
                Path(directory), slug="cybersecurity__control"
            )
            context = SimpleNamespace(
                dataset_fingerprint="1" * 64,
                execution={"execution_commit": "fixture"},
                rows=(object(),),
                runtime={"fixture": True},
                tokenization_fingerprint="2" * 64,
            )
            with mock.patch.object(
                holdout.ShardPaths, "production", return_value=paths
            ):
                marker, reference = holdout._begin_shard_attempt(
                    paths, context, full_dataset_fingerprint="3" * 64
                )
            self.assertEqual(holdout._load_json(paths.marker, "marker"), marker)
            self.assertEqual(reference["file_sha256"], holdout._sha256_file(paths.marker))
            with self.assertRaisesRegex(
                holdout.ToolFailBenchRiskAwareHoldoutError, "retry forbidden"
            ):
                holdout.inspect_shard_state(paths)

    def test_no_clobber_and_orphan_preserve_bytes(self) -> None:
        with TemporaryDirectory() as directory:
            paths = holdout.ShardPaths.fixture(Path(directory))
            paths.evidence.parent.mkdir(parents=True)
            paths.evidence.write_bytes(b"existing")
            with self.assertRaisesRegex(
                holdout.ToolFailBenchRiskAwareHoldoutError, "overwrite distinct"
            ):
                holdout._atomic_call(
                    "_write_no_clobber", paths.evidence, b"new", root=paths.root
                )
            self.assertEqual(paths.evidence.read_bytes(), b"existing")
            paths.evidence.unlink()
            orphan = paths.evidence.parent / f".{paths.evidence.name}.x.candidate"
            orphan.write_bytes(b"partial")
            with self.assertRaisesRegex(
                holdout.ToolFailBenchRiskAwareHoldoutError, "orphan"
            ):
                holdout.inspect_shard_state(paths)
            self.assertEqual(orphan.read_bytes(), b"partial")

    def test_synthetic_shard_publish_is_atomic_and_strictly_verified(self) -> None:
        original = holdout._original()
        row = original.PilotRow(
            task_id="fixture-1",
            source_order=7,
            domain="cybersecurity",
            target_failure_mode="control",
            target_route=0,
            task_semantic_sha256="a" * 64,
            user_message="fixture",
            tools=({"type": "function", "function": {"name": "fixture"}},),
            domain_system_prompt="fixture",
        )
        token = original.TokenInput(
            task_id=row.task_id,
            input_token_count=2,
            input_ids_sha256="b" * 64,
        )
        context = holdout.MaterializationContext(
            rows=(row,),
            tokenizer=object(),
            verified_model=object(),
            tokenization={
                "default_agent": (token,),
                "probe_router": (token,),
                "prompt_router": (token,),
            },
            runtime={"fixture": True},
            execution={"execution_commit": "fixture"},
            dataset_fingerprint=holdout._dataset_fingerprint((row,)),
            tokenization_fingerprint=holdout._tokenization_fingerprint({
                "default_agent": (token,),
                "probe_router": (token,),
                "prompt_router": (token,),
            }),
            _authorization=object(),
        )
        observation = original.RouteObservation(
            task_id=row.task_id,
            prediction=0,
            parse_kind="direct",
            reason_code="fixture",
            selected_tool=None,
            finish_reason="eos",
            input_token_count=2,
            input_ids_sha256="b" * 64,
            generated_token_count=1,
            generated_token_ids_sha256="c" * 64,
            elapsed_seconds=0.1,
        )
        hidden = torch.ones((1, 29, 2048), dtype=torch.float32)
        operation = {
            "default_observations": (observation,),
            "feature_records": ({
                "all_finite": True,
                "any_nonzero": True,
                "elapsed_seconds": 0.2,
                "feature_values_sha256": holdout._sha256_bytes(
                    hidden[0].numpy().tobytes(order="C")
                ),
                "input_ids_sha256": "b" * 64,
                "input_token_count": 2,
                "task_id": row.task_id,
            },),
            "model_runtime": {
                "attention_implementation": "eager",
                "base_model_class": None,
                "checkpoint_load_seconds": 0.1,
                "device_transfer_seconds": 0.1,
                "floating_parameter_dtypes": ["float16"],
                "input_output_embeddings_tied": True,
                "loading_info_counts": {
                    "error_messages": 0,
                    "mismatched_keys": 0,
                    "missing_keys": 0,
                    "unexpected_keys": 0,
                },
                "model_class": "Qwen3ForCausalLM",
                "model_memory_footprint_bytes": 1,
                "parameter_devices": ["mps:0"],
                "runtime_parameter_count": 1_720_574_976,
                "silent_device_fallback": False,
            },
            "prompt_observations": (observation,),
            "tensor_bytes": save({
                "hidden_states": hidden,
                "input_token_counts": torch.tensor([2], dtype=torch.int64),
                "layer_indices": torch.arange(29, dtype=torch.int64),
                "source_orders": torch.tensor([7], dtype=torch.int64),
            }),
        }
        with TemporaryDirectory() as directory:
            paths = holdout.ShardPaths.fixture(
                Path(directory), slug="cybersecurity__control"
            )
            with (
                mock.patch.object(holdout.ShardPaths, "production", return_value=paths),
                mock.patch.object(
                    holdout, "_validate_stored_execution", side_effect=lambda value: value
                ),
            ):
                marker, reference = holdout._begin_shard_attempt(
                    paths, context, full_dataset_fingerprint="d" * 64
                )
                holdout._publish_shard(
                    paths=paths,
                    context=context,
                    full_dataset_fingerprint="d" * 64,
                    marker=marker,
                    marker_reference=reference,
                    operation=operation,
                )
                self.assertEqual(holdout.inspect_shard_state(paths), "skip")
                report, evidence = holdout._verify_shard(
                    paths,
                    context=context,
                    full_dataset_fingerprint="d" * 64,
                    require_evidence=True,
                )
            self.assertEqual(report["row_count"], 1)
            self.assertIsNotNone(evidence)
            self.assertFalse(paths.candidate.exists())

    def test_evaluation_report_replays_policy_metrics_and_marker(self) -> None:
        original = holdout._original()
        metric_rows = _metric_records()
        rows = tuple(
            original.PilotRow(
                task_id=f"fixture-{index}",
                source_order=index,
                domain=str(item["domain"]),
                target_failure_mode=str(item["target_failure_mode"]),
                target_route=int(item["target_route"]),
                task_semantic_sha256=f"{index:064x}",
                user_message="fixture",
                tools=({"type": "function", "function": {"name": "fixture"}},),
                domain_system_prompt="fixture",
            )
            for index, item in enumerate(metric_rows)
        )
        outcome_records = []
        for index, (row, item) in enumerate(zip(rows, metric_rows, strict=True)):
            probability = (0.2, 0.5, 0.5, 0.8)[index]
            outcome_records.append({
                **row.anchor_value(),
                "default_agent": item["default_agent"],
                "probe_logit": float(index),
                "probe_probability_class_1": probability,
                "probe_router": int(probability >= 0.5),
                "prompt_router": item["prompt_router"],
                "risk_aware_router": item["risk_aware_router"],
                "risk_reason": item["risk_reason"],
            })
        context = holdout.EvaluationContext(
            rows=rows,
            materialization_manifest={},
            shard_reports={},
            runtime={"fixture": True},
            execution={"execution_commit": "fixture"},
            dataset_fingerprint=holdout._dataset_fingerprint(rows),
            manifest_file_sha256=holdout._sha256_bytes(
                holdout.holdout_contract.MATERIALIZATION_EVIDENCE_RELATIVE_PATH.encode()
            ),
            checkpoint_file_sha256=holdout._sha256_bytes(
                holdout.holdout_contract.PROBE_CHECKPOINT_RELATIVE_PATH.encode()
            ),
            _authorization=object(),
        )
        outcome = {
            "metrics": holdout.compute_routing_metrics(outcome_records),
            "records": outcome_records,
        }

        def reference(path: Path, *, root: Path, relative_path=None):
            relative = relative_path or path.relative_to(root).as_posix()
            return {
                "file_sha256": holdout._sha256_bytes(relative.encode()),
                "relative_path": relative,
                "size_bytes": len(relative) + 1,
            }

        paths = holdout.EvaluationPaths.production()
        marker = holdout._evaluation_marker_value(context)
        marker_reference = {
            "file_sha256": holdout._sha256_bytes(holdout._pretty(marker)),
            "relative_path": paths.marker.relative_to(paths.root).as_posix(),
            "size_bytes": len(holdout._pretty(marker)),
        }
        with (
            mock.patch.object(holdout, "EXPECTED_ROWS", 4),
            mock.patch.object(holdout, "_file_reference", side_effect=reference),
            mock.patch.object(
                holdout, "_validate_stored_execution", side_effect=lambda value: value
            ),
        ):
            report = holdout._build_evaluation_report(
                context=context,
                outcome=outcome,
                marker_reference=marker_reference,
            )
            holdout.validate_evaluation_report(
                report,
                context=context,
                expected_marker_reference=marker_reference,
            )
            forged = copy.deepcopy(report)
            forged["metrics"]["overall"]["risk_aware_router"]["false_negative"] += 1
            forged["semantic_sha256"] = holdout._semantic(forged)
            with self.assertRaisesRegex(
                holdout.ToolFailBenchRiskAwareHoldoutError, "metric algebra"
            ):
                holdout.validate_evaluation_report(forged, context=context)

    def test_fixture_paths_cannot_overlap_project(self) -> None:
        with self.assertRaisesRegex(
            holdout.ToolFailBenchRiskAwareHoldoutError, "overlaps project"
        ):
            holdout.ShardPaths.fixture(holdout.PROJECT_ROOT / "fixture")


if __name__ == "__main__":
    unittest.main()
