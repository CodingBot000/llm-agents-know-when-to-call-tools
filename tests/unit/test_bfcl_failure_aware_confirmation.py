from __future__ import annotations

import copy
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock
import warnings

from agent_tool_reliability.agent import bfcl_failure_aware_confirmation as bfcl


def _metric_records() -> list[dict[str, object]]:
    return [
        {
            "category": "irrelevance",
            "probe_router": 0,
            "prompt_router": None,
            "risk_aware_router": 0,
            "risk_reason": "low_probability_direct",
            "routing_label": "direct",
            "target_route": 0,
        },
        {
            "category": "simple",
            "probe_router": 0,
            "prompt_router": None,
            "risk_aware_router": 1,
            "risk_reason": "uncertainty_prompt_null_fail_safe",
            "routing_label": "tool",
            "target_route": 1,
        },
        {
            "category": "multiple",
            "probe_router": 1,
            "prompt_router": 0,
            "risk_aware_router": 0,
            "risk_reason": "uncertainty_prompt_secondary",
            "routing_label": "tool",
            "target_route": 1,
        },
        {
            "category": "parallel",
            "probe_router": 1,
            "prompt_router": 1,
            "risk_aware_router": 1,
            "risk_reason": "high_probability_tool",
            "routing_label": "tool",
            "target_route": 1,
        },
    ]


def _row(index: int) -> bfcl.BFCLRow:
    direct = index < 239
    category = "irrelevance" if direct else "simple"
    return bfcl.BFCLRow(
        task_id=f"fixture-{index:03d}",
        position=index,
        source_file=f"{category}.json",
        source_order=index,
        selection_rank=index,
        category=category,
        routing_label="direct" if direct else "tool",
        target_route=0 if direct else 1,
        task_semantic_sha256=f"{index + 1:064x}",
        question_sha256=f"{index + 2:064x}",
        tools_sha256=f"{index + 3:064x}",
        user_message="fixture",
        tools=({"type": "function", "function": {"name": "fixture"}},),
    )


class BFCLFailureAwareConfirmationTests(unittest.TestCase):
    def test_shard_plan_is_exact_and_complete(self) -> None:
        self.assertEqual(len(bfcl.shard_slugs()), 9)
        self.assertEqual(bfcl.shard_slugs()[0], "irrelevance_00")
        self.assertEqual(bfcl.shard_slugs()[-1], "parallel_multiple")
        self.assertEqual(sum(item["row_count"] for item in bfcl.contract.SHARDS), 479)

    def test_metrics_treat_null_as_incorrect_and_use_fixed_cost(self) -> None:
        metrics = bfcl.compute_routing_metrics(_metric_records())
        prompt = metrics["overall"]["prompt_router"]
        risk = metrics["overall"]["risk_aware_router"]
        self.assertEqual(prompt["assigned"], 4)
        self.assertEqual(prompt["null"], 2)
        self.assertEqual(prompt["false_negative"], 2)
        self.assertEqual(prompt["false_positive"], 1)
        self.assertEqual(prompt["risk_cost_numerator"], 9)
        self.assertEqual(prompt["risk_cost_per_assigned_q12"], "2.250000000000")
        self.assertEqual(risk["risk_cost_numerator"], 4)

    def test_risk_policy_has_inclusive_boundaries_and_null_fail_safe(self) -> None:
        self.assertEqual(bfcl.apply_risk_policy(0.2, 1), (0, "low_probability_direct"))
        self.assertEqual(bfcl.apply_risk_policy(0.8, 0), (1, "high_probability_tool"))
        self.assertEqual(
            bfcl.apply_risk_policy(0.5, None),
            (1, "uncertainty_prompt_null_fail_safe"),
        )
        self.assertEqual(
            bfcl.apply_risk_policy(0.5, 0), (0, "uncertainty_prompt_secondary")
        )

    def test_metric_input_rejects_empty_and_bool_integer_alias(self) -> None:
        with self.assertRaisesRegex(bfcl.BFCLFailureAwareConfirmationError, "empty"):
            bfcl.compute_routing_metrics([])
        forged = copy.deepcopy(_metric_records())
        forged[0]["probe_router"] = True
        with self.assertRaisesRegex(bfcl.BFCLFailureAwareConfirmationError, "prediction"):
            bfcl.compute_routing_metrics(forged)

    def test_q12_is_half_even_and_nonfinite_rejected(self) -> None:
        self.assertEqual(bfcl._q12(0.1234567890125), "0.123456789012")
        with self.assertRaisesRegex(bfcl.BFCLFailureAwareConfirmationError, "finite"):
            bfcl._q12(float("nan"))

    def test_tracked_scanner_rejects_raw_and_row_scale_values(self) -> None:
        safe_counts = bfcl._prompt_parse_kind_counts(
            {"direct": 2, "null": 1, "tool": 3}
        )
        self.assertEqual(
            safe_counts,
            [
                {"count": 2, "parse_kind": "direct"},
                {"count": 1, "parse_kind": "null"},
                {"count": 3, "parse_kind": "tool"},
            ],
        )
        bfcl._scan_tracked({"aggregate": {"correct": 3}, "parse_counts": safe_counts})
        with self.assertRaisesRegex(bfcl.BFCLFailureAwareConfirmationError, "raw key"):
            bfcl._scan_tracked({"nested": {"predictions": [1]}})
        with self.assertRaisesRegex(bfcl.BFCLFailureAwareConfirmationError, "raw key"):
            bfcl._scan_tracked({"prompt_parse_kinds": {"tool": 3}})
        with self.assertRaisesRegex(bfcl.BFCLFailureAwareConfirmationError, "row-scale"):
            bfcl._scan_tracked({"aggregate": list(range(479))})

    def test_fatal_warning_stops_before_continuation(self) -> None:
        calls: list[str] = []

        def operation() -> None:
            calls.append("entered")
            warnings.warn("synthetic", RuntimeWarning, stacklevel=1)
            calls.append("continued")

        with self.assertRaisesRegex(
            bfcl.BFCLFailureAwareConfirmationError,
            "fatal RuntimeWarning: synthetic",
        ):
            bfcl._fatal_warning("fixture", operation)
        self.assertEqual(calls, ["entered"])

    def test_fixture_root_cannot_overlap_project(self) -> None:
        with self.assertRaisesRegex(bfcl.BFCLFailureAwareConfirmationError, "overlaps"):
            bfcl.ShardPaths.fixture(bfcl.PROJECT_ROOT)

    def test_durable_shard_marker_blocks_retry(self) -> None:
        with TemporaryDirectory() as directory:
            paths = bfcl.ShardPaths.fixture(Path(directory), slug="irrelevance_00")
            context = SimpleNamespace(
                contract_value={"semantic_sha256": "a" * 64},
                dataset_fingerprint="b" * 64,
                execution={"execution_commit": "fixture"},
                rows=(object(),),
                runtime={"fixture": True},
                tokenization_fingerprint="c" * 64,
            )
            with mock.patch.object(bfcl.ShardPaths, "production", return_value=paths):
                marker, reference = bfcl._begin_shard_attempt(
                    paths, context, full_dataset_fingerprint="d" * 64
                )
            self.assertEqual(bfcl._load_json(paths.marker, "marker", root=paths.root), marker)
            self.assertEqual(reference["file_sha256"], bfcl._sha256_file(paths.marker))
            with self.assertRaisesRegex(bfcl.BFCLFailureAwareConfirmationError, "retry forbidden"):
                bfcl.inspect_shard_state(paths)

    def test_synthetic_shard_publish_is_pair_atomic_and_strict(self) -> None:
        import torch
        from safetensors.torch import save

        shared = bfcl._shared()
        row = _row(0)
        token = shared.TokenInput(
            task_id=row.task_id,
            input_token_count=2,
            input_ids_sha256="a" * 64,
        )
        context = bfcl.MaterializationContext(
            rows=(row,),
            tokenizer=object(),
            verified_model=object(),
            tokenization={"probe_router": (token,), "prompt_router": (token,)},
            runtime={"fixture": True},
            execution={"execution_commit": "fixture"},
            dataset_fingerprint=bfcl._dataset_fingerprint((row,)),
            tokenization_fingerprint=bfcl._tokenization_fingerprint(
                {"probe_router": (token,), "prompt_router": (token,)}
            ),
            contract_value={"semantic_sha256": "b" * 64},
            _authorization=object(),
        )
        observation = shared.RouteObservation(
            task_id=row.task_id,
            prediction=0,
            parse_kind="direct",
            reason_code="exact_direct",
            selected_tool=None,
            finish_reason="eos",
            input_token_count=2,
            input_ids_sha256="a" * 64,
            generated_token_count=1,
            generated_token_ids_sha256="c" * 64,
            elapsed_seconds=0.1,
        )
        hidden = torch.ones((1, 29, 2048), dtype=torch.float32)
        feature = {
            "all_finite": True,
            "any_nonzero": True,
            "elapsed_seconds": 0.2,
            "feature_values_sha256": bfcl._sha256_bytes(
                hidden[0].numpy().tobytes(order="C")
            ),
            "input_ids_sha256": "a" * 64,
            "input_token_count": 2,
            "task_id": row.task_id,
        }
        operation = {
            "feature_records": (feature,),
            "model_runtime": {
                "attention_implementation": "eager",
                "base_model_class": shared.EXPECTED_BASE_MODEL_CLASS,
                "checkpoint_load_seconds": 0.1,
                "device_transfer_seconds": 0.1,
                "floating_parameter_dtypes": ["float16"],
                "input_output_embeddings_tied": True,
                "loading_info_counts": {
                    "error_msgs": 0,
                    "mismatched_keys": 0,
                    "missing_keys": 0,
                    "unexpected_keys": 0,
                },
                "model_class": shared.EXPECTED_MODEL_CLASS,
                "model_memory_footprint_bytes": 1,
                "parameter_devices": ["mps"],
                "runtime_parameter_count": shared.EXPECTED_PARAMETER_COUNT,
                "silent_device_fallback": False,
            },
            "prompt_observations": (observation,),
            "tensor_bytes": save(
                {
                    "hidden_states": hidden,
                    "input_token_counts": torch.tensor([2], dtype=torch.int64),
                    "layer_indices": torch.arange(29, dtype=torch.int64),
                    "source_positions": torch.tensor([0], dtype=torch.int64),
                }
            ),
        }
        with TemporaryDirectory() as directory:
            paths = bfcl.ShardPaths.fixture(Path(directory), slug="irrelevance_00")
            with (
                mock.patch.object(bfcl.ShardPaths, "production", return_value=paths),
                mock.patch.object(bfcl, "_validate_stored_execution", return_value={}),
            ):
                marker, reference = bfcl._begin_shard_attempt(
                    paths, context, full_dataset_fingerprint="d" * 64
                )
                bfcl._publish_shard(
                    context=context,
                    full_dataset_fingerprint="d" * 64,
                    paths=paths,
                    marker=marker,
                    marker_reference=reference,
                    operation=operation,
                )
                self.assertEqual(bfcl.inspect_shard_state(paths), "skip")
                report = bfcl._load_json(
                    paths.final_report, "report", root=paths.root
                )
                bfcl.validate_shard_report(
                    report,
                    context=context,
                    tensor_path=paths.final_tensor,
                    paths=paths,
                    full_dataset_fingerprint="d" * 64,
                    expected_marker_reference=reference,
                    numeric_tensor=True,
                )
            self.assertFalse(paths.candidate.exists())

    def test_evaluation_state_preserves_candidate_and_orphan(self) -> None:
        with TemporaryDirectory() as directory:
            paths = bfcl.EvaluationPaths.fixture(Path(directory))
            self.assertEqual(bfcl.inspect_evaluation_state(paths), "start")
            paths.candidate.mkdir(parents=True)
            with self.assertRaisesRegex(bfcl.BFCLFailureAwareConfirmationError, "retry forbidden"):
                bfcl.inspect_evaluation_state(paths)
            paths.candidate.rmdir()
            paths.evidence.parent.mkdir(parents=True)
            orphan = paths.evidence.parent / f".{paths.evidence.name}.x.candidate"
            orphan.write_bytes(b"partial")
            with self.assertRaisesRegex(bfcl.BFCLFailureAwareConfirmationError, "orphan"):
                bfcl.inspect_evaluation_state(paths)
            self.assertEqual(orphan.read_bytes(), b"partial")

    def test_full_report_replays_policy_and_metric_algebra(self) -> None:
        rows = tuple(_row(index) for index in range(479))
        materialized = {
            row.position: {"prompt_router": {"prediction": row.target_route}}
            for row in rows
        }
        contract_value = bfcl._load_json(
            bfcl.PROJECT_ROOT / bfcl.contract.CONTRACT_RELATIVE_PATH, "contract"
        )
        context = bfcl.EvaluationContext(
            rows=rows,
            materialized=materialized,
            runtime={"fixture": True},
            execution={"execution_commit": "fixture"},
            dataset_fingerprint=bfcl._dataset_fingerprint(rows),
            manifest={},
            manifest_file_sha256="a" * 64,
            checkpoint_file_sha256="b" * 64,
            contract_value=contract_value,
            _authorization=object(),
        )
        records = []
        for row in rows:
            probability = 0.1 if row.target_route == 0 else 0.9
            logit = math.log(probability / (1.0 - probability))
            route, reason = bfcl.apply_risk_policy(probability, row.target_route)
            records.append(
                {
                    **row.anchor_value(),
                    "probe_logit": logit,
                    "probe_probability_class_1": probability,
                    "probe_router": row.target_route,
                    "prompt_router": row.target_route,
                    "risk_aware_router": route,
                    "risk_reason": reason,
                }
            )
        marker = {
            "file_sha256": "c" * 64,
            "relative_path": bfcl.EvaluationPaths.production().marker.relative_to(
                bfcl.PROJECT_ROOT
            ).as_posix(),
            "size_bytes": 1,
        }
        report = bfcl._build_evaluation_report(
            context=context,
            outcome={"metrics": bfcl.compute_routing_metrics(records), "records": records},
            marker_reference=marker,
        )
        with mock.patch.object(bfcl, "_validate_stored_execution", return_value={}):
            bfcl.validate_evaluation_report(
                report, context=context, expected_marker_reference=marker
            )
            forged = copy.deepcopy(report)
            forged["metrics"]["overall"]["probe_router"]["false_negative"] = 1
            forged["semantic_sha256"] = bfcl._semantic(forged)
            with self.assertRaisesRegex(
                bfcl.BFCLFailureAwareConfirmationError, "metric algebra"
            ):
                bfcl.validate_evaluation_report(forged, context=context)


if __name__ == "__main__":
    unittest.main()
