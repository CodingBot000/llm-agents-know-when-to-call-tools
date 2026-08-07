from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from safetensors import safe_open
from safetensors.torch import save_file
import torch

from agent_tool_reliability.datasets.probe_materialization import (
    MATERIALIZATION_PLAN_VERSION,
    MATERIALIZATION_SCOPE,
    ProbeMaterializationPlan,
    build_probe_materialization_plan,
)
from agent_tool_reliability.datasets.probe_split import (
    CATEGORY_ENVIRONMENTS,
    DEVELOPMENT_SMOKE_IDS,
    EXPECTED_FULL_ROWS_SEMANTIC_SHA256,
    ProbeSplitPolicy,
    build_prepared_probe_split,
)
from agent_tool_reliability.datasets.when2tool import (
    DIFFICULTY_ORDER,
    When2ToolTask,
    canonical_json_bytes,
    sha256_bytes,
    task_sha256,
)
from agent_tool_reliability.evaluation.probe_materialization_protocol import (
    LabelObservation,
    RoundObservation,
)
from agent_tool_reliability.models.probe_materialization_artifacts import (
    EXPECTED_EXECUTION_ANCHOR_PATHS,
    ProbeMaterializationArtifactError,
    ProbeMaterializationStaleArtifactError,
    build_feature_shard_report,
    build_label_shard_report,
    build_preflight_evidence,
    build_preflight_feature_report,
    build_preflight_label_report,
    capture_probe_execution_anchors,
    check_feature_shard_resume,
    check_label_shard_resume,
    check_preflight_resume,
    load_verified_feature_readiness_records,
    load_verified_label_readiness_records,
    resolve_phase1g_output_paths,
    resolve_preflight_artifact_paths,
    verify_feature_shard_artifact,
    verify_feature_shard_report,
    verify_label_shard_report,
    verify_preflight_evidence,
    verify_preflight_feature_artifact,
    verify_preflight_feature_report,
    verify_preflight_label_report,
    write_feature_shard_artifact_atomic,
    write_feature_shard_report_atomic,
    write_label_shard_report_atomic,
    write_preflight_evidence_atomic,
    write_preflight_feature_artifact_atomic,
    write_preflight_feature_report_atomic,
    write_preflight_label_report_atomic,
)
from agent_tool_reliability.models.qwen3_probe_materialization import (
    ProbeHiddenExtractionRun,
    ProbeHiddenObservation,
    ProbeLabelGenerationRun,
    ProbeInputItem,
    ProbeInputSummary,
    ProbeModelRuntime,
    ProbeTaskRuntime,
)


SYNTHETIC_POLICY = ProbeSplitPolicy(source_test_rows_card_reported=2_249)


def _synthetic_tasks() -> tuple[When2ToolTask, ...]:
    tasks: list[When2ToolTask] = []
    environments = [
        environment
        for _, category_environments in CATEGORY_ENVIRONMENTS
        for environment in category_environments
    ]
    for environment_index, environment in enumerate(environments, start=1):
        for difficulty_code, difficulty in enumerate(DIFFICULTY_ORDER, start=1):
            for ordinal in range(1, 21):
                task_id = environment_index * 10_000 + difficulty_code * 1_000 + ordinal
                tasks.append(
                    When2ToolTask(
                        id=task_id,
                        difficulty=difficulty,
                        multi_step=False,
                        instruction=f"synthetic input {task_id}",
                        env_name=environment,
                        tools=("synthetic_tool",),
                        parameters={"synthetic_id": task_id},
                        answer=f"synthetic target {task_id}",
                        steps=(),
                        tags=("synthetic",),
                    )
                )
    return tuple(tasks)


def _fixed_plan() -> ProbeMaterializationPlan:
    tasks = _synthetic_tasks()
    by_id = {task.id: task for task in tasks}
    split = build_prepared_probe_split(
        tasks,
        smoke_hashes={
            task_id: task_sha256(by_id[task_id])
            for task_id in DEVELOPMENT_SMOKE_IDS
        },
        predecessor_manifest_sha256="a" * 64,
        policy=SYNTHETIC_POLICY,
    )
    built = build_probe_materialization_plan(
        tasks, split.index_value, policy=SYNTHETIC_POLICY
    )
    pinned = replace(
        built, source_rows_sha256=EXPECTED_FULL_ROWS_SEMANTIC_SHA256
    )
    payload = {
        "assignment_sha256": pinned.assignment_sha256,
        "plan_version": MATERIALIZATION_PLAN_VERSION,
        "scope": MATERIALIZATION_SCOPE,
        "shards": [shard.to_json_value() for shard in pinned.shards],
        "source_rows_sha256": pinned.source_rows_sha256,
    }
    return replace(
        pinned, plan_sha256=sha256_bytes(canonical_json_bytes(payload))
    )


def _model_runtime(kind: str) -> ProbeModelRuntime:
    return ProbeModelRuntime(
        model_class="Qwen3ForCausalLM",
        base_model_class=None if kind == "label" else "Qwen3Model",
        runtime_parameter_count=1_720_574_976,
        input_output_embeddings_tied=True,
        model_memory_footprint_bytes=3_441_150_208,
        parameter_devices=("mps",),
        floating_parameter_dtypes=("float16",),
        loading_info_counts={
            "error_msgs": 0,
            "mismatched_keys": 0,
            "missing_keys": 0,
            "unexpected_keys": 0,
        },
        checkpoint_load_seconds=0.1,
        device_transfer_seconds=0.0,
    )


def _round(*, parse_kind: str = "final", terminal: bool = False) -> RoundObservation:
    return RoundObservation(
        round_index=1,
        input_token_count=32,
        input_ids_sha256="1" * 64,
        generated_token_count=1_024 if terminal else 2,
        generated_token_ids_sha256="2" * 64,
        finish_reason="length_limit" if terminal else "eos",
        generation_seconds=0.01,
        parse_kind=parse_kind,
        reason_code="length_limit" if terminal else "single_box",
        cache_returned=True,
        scores_returned=False,
        logits_returned=False,
        hidden_states_returned=False,
        attentions_returned=False,
    )


def _label_run(shard: object) -> ProbeLabelGenerationRun:
    observations: list[LabelObservation] = []
    runtimes: list[ProbeTaskRuntime] = []
    for index, row in enumerate(shard.rows):
        if index == len(shard.rows) - 1:
            label = None
            status = "unresolved"
            current_round = _round(parse_kind="terminal_failure", terminal=True)
            terminal_failures = 1
            terminal_reason = "length_limit"
        else:
            label = index % 2
            status = "correct" if label == 0 else "wrong_value"
            current_round = _round()
            terminal_failures = 0
            terminal_reason = (
                "exact_normalized_match" if label == 0 else "normalized_mismatch"
            )
        observations.append(
            LabelObservation(
                task_id=row.task_id,
                environment=row.environment,
                difficulty=row.difficulty,
                source_semantic_sha256=row.source_semantic_sha256,
                status=status,
                derived_tool_necessary=label,
                terminal_reason=terminal_reason,
                rounds=(current_round,),
                rejected_tool_call_attempts=0,
                format_failures=0,
                ambiguous_actions=0,
                terminal_failures=terminal_failures,
            )
        )
        runtimes.append(
            ProbeTaskRuntime(
                task_id=row.task_id,
                elapsed_seconds=0.02,
                input_tokens=current_round.input_token_count,
                generated_tokens=current_round.generated_token_count,
                rounds=1,
            )
        )
    return ProbeLabelGenerationRun(
        observations=tuple(observations),
        task_runtime=tuple(runtimes),
        model_runtime=_model_runtime("label"),
    )


def _feature_run(shard: object) -> ProbeHiddenExtractionRun:
    shape = (len(shard.rows), 29, 2_048)
    hidden = torch.arange(1, torch.tensor(shape).prod().item() + 1, dtype=torch.float32)
    hidden = hidden.reshape(shape).contiguous()
    task_ids = torch.tensor(shard.task_ids, dtype=torch.int64)
    counts_tuple = tuple(100 + index for index in range(len(shard.rows)))
    counts = torch.tensor(counts_tuple, dtype=torch.int64)
    layers = torch.arange(29, dtype=torch.int64)
    observations: list[ProbeHiddenObservation] = []
    runtimes: list[ProbeTaskRuntime] = []
    for index, row in enumerate(shard.rows):
        row_hash = sha256(hidden[index].numpy().tobytes(order="C")).hexdigest()
        observations.append(
            ProbeHiddenObservation(
                task_id=row.task_id,
                environment=row.environment,
                difficulty=row.difficulty,
                source_semantic_sha256=row.source_semantic_sha256,
                input_token_count=counts_tuple[index],
                last_token_index=counts_tuple[index] - 1,
                last_token_id=10_000 + index,
                input_ids_sha256=f"{index + 1:064x}",
                feature_shape=(29, 2_048),
                feature_values_sha256=row_hash,
                all_finite=True,
                any_nonzero=True,
            )
        )
        runtimes.append(
            ProbeTaskRuntime(
                task_id=row.task_id,
                elapsed_seconds=0.03,
                input_tokens=counts_tuple[index],
                generated_tokens=0,
                rounds=0,
            )
        )
    return ProbeHiddenExtractionRun(
        hidden_states=hidden,
        task_ids=task_ids,
        input_token_counts=counts,
        layer_indices=layers,
        observations=tuple(observations),
        task_runtime=tuple(runtimes),
        model_runtime=_model_runtime("feature"),
    )


def _tensor_values(run: ProbeHiddenExtractionRun) -> dict[str, torch.Tensor]:
    return {
        "hidden_states": run.hidden_states.detach().clone().contiguous(),
        "input_token_counts": run.input_token_counts.detach().clone().contiguous(),
        "layer_indices": run.layer_indices.detach().clone().contiguous(),
        "task_ids": run.task_ids.detach().clone().contiguous(),
    }


def _inputs(shard: object, kind: str) -> ProbeInputSummary:
    selected: list[ProbeInputItem] = []
    for index, row in enumerate(shard.rows):
        count = 32 if kind == "label" else 100 + index
        input_hash = "1" * 64 if kind == "label" else f"{index + 1:064x}"
        selected.append(
            ProbeInputItem(
                task_id=row.task_id,
                source_semantic_sha256=row.source_semantic_sha256,
                token_count=count,
                last_token_index=count - 1,
                last_token_id=10_000 + index,
                input_ids_sha256=input_hash,
            )
        )
    values = tuple(selected)
    counts = [item.token_count for item in values]
    return ProbeInputSummary(
        kind=kind,
        selected=values,
        aggregate_sha256=sha256_bytes(
            canonical_json_bytes([item.to_dict() for item in values])
        ),
        total_tokens=sum(counts),
        min_tokens=min(counts),
        max_tokens=max(counts),
    )


class ProbeMaterializationArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.plan = _fixed_plan()
        cls.shard = cls.plan.shards[0]
        cls.label_run = _label_run(cls.shard)
        cls.feature_run = _feature_run(cls.shard)
        cls.label_inputs = _inputs(cls.shard, "label")
        cls.feature_inputs = _inputs(cls.shard, "feature")
        environment_order = [
            environment
            for _, environments in CATEGORY_ENVIRONMENTS
            for environment in environments
        ]
        difficulty_cycle = ("easy", "medium", "hard")
        preflight_rows = tuple(
            next(
                row
                for row in cls.plan.rows
                if row.environment == environment
                and row.difficulty == difficulty_cycle[index % 3]
            )
            for index, environment in enumerate(environment_order)
        )
        cls.preflight_group = SimpleNamespace(
            rows=preflight_rows,
            task_ids=tuple(row.task_id for row in preflight_rows),
        )
        cls.preflight_label_run = _label_run(cls.preflight_group)
        cls.preflight_feature_run = _feature_run(cls.preflight_group)
        cls.preflight_label_inputs = _inputs(cls.preflight_group, "label")
        cls.preflight_feature_inputs = _inputs(cls.preflight_group, "feature")
        cls.preflight_contract = {
            "difficulty_counts": {"easy": 5, "hard": 5, "medium": 5},
            "feature_input_sha256": cls.preflight_feature_inputs.aggregate_sha256,
            "label_input_sha256": cls.preflight_label_inputs.aggregate_sha256,
            "required_before_full_run": True,
            "selection_algorithm": "synthetic-exact15-v1",
            "success_means": "15 infrastructure-complete label and feature rows",
            "task_count": 15,
            "task_ids": list(cls.preflight_group.task_ids),
        }

    def _paths(self, project: Path):
        (project / ".gitignore").write_text(
            "/experiments/local/\n", encoding="utf-8"
        )
        root = project / "experiments/local/phase1g/CalculatorEnv__easy"
        return resolve_phase1g_output_paths(
            label_report=root / "labels.json",
            feature_tensors=root / "features.safetensors",
            feature_report=root / "features.json",
            project_root=project,
        )

    def _contract(self, project: Path) -> tuple[Path, dict[str, object]]:
        for relative in (*EXPECTED_EXECUTION_ANCHOR_PATHS, "uv.lock"):
            source = project / relative
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_text(f"test anchor: {relative}\n", encoding="utf-8")
        path = project / "contract.json"
        path.write_text('{"contract_version":1}\n', encoding="utf-8")
        return path, capture_probe_execution_anchors(
            project_root=project,
            materialization_contract_path=path,
        )

    def _preflight_paths(self, project: Path):
        (project / ".gitignore").write_text(
            "/experiments/local/\n", encoding="utf-8"
        )
        local = project / "experiments/local/phase1g/preflight"
        return resolve_preflight_artifact_paths(
            label_report=local / "labels.json",
            feature_tensors=local / "features.safetensors",
            feature_report=local / "features.json",
            tracked_evidence=(
                project
                / "experiments/manifests/phase1g_qwen3_1_7b_preflight.v1.json"
            ),
            project_root=project,
        )

    def _write_valid_pair(self, project: Path):
        paths = self._paths(project)
        contract, anchors = self._contract(project)
        label_value = build_label_shard_report(
            plan=self.plan,
            shard=self.shard,
            run=self.label_run,
            label_inputs=self.label_inputs,
            materialization_contract_path=contract,
            execution_anchors=anchors,
            project_root=project,
        )
        label = write_label_shard_report_atomic(
            paths.label_report,
            label_value,
            plan=self.plan,
            shard=self.shard,
            label_inputs=self.label_inputs,
            materialization_contract_path=contract,
            execution_anchors=anchors,
            project_root=project,
        )
        feature = write_feature_shard_artifact_atomic(
            paths.feature_tensors,
            self.feature_run,
            plan=self.plan,
            shard=self.shard,
            feature_inputs=self.feature_inputs,
            materialization_contract_path=contract,
            execution_anchors=anchors,
            project_root=project,
        )
        feature_value = build_feature_shard_report(
            plan=self.plan,
            shard=self.shard,
            run=self.feature_run,
            feature_inputs=self.feature_inputs,
            feature_artifact_path=paths.feature_tensors,
            materialization_contract_path=contract,
            execution_anchors=anchors,
            project_root=project,
        )
        feature_report = write_feature_shard_report_atomic(
            paths.feature_report,
            feature_value,
            feature_artifact_path=paths.feature_tensors,
            plan=self.plan,
            shard=self.shard,
            feature_inputs=self.feature_inputs,
            materialization_contract_path=contract,
            execution_anchors=anchors,
            project_root=project,
        )
        return paths, contract, anchors, label, feature, feature_report

    def _write_preflight(self, project: Path):
        paths = self._preflight_paths(project)
        contract, anchors = self._contract(project)
        label_value = build_preflight_label_report(
            plan=self.plan,
            preflight_contract=self.preflight_contract,
            run=self.preflight_label_run,
            label_inputs=self.preflight_label_inputs,
            materialization_contract_path=contract,
            execution_anchors=anchors,
            project_root=project,
        )
        label = write_preflight_label_report_atomic(
            paths.label_report,
            label_value,
            plan=self.plan,
            preflight_contract=self.preflight_contract,
            label_inputs=self.preflight_label_inputs,
            materialization_contract_path=contract,
            execution_anchors=anchors,
            project_root=project,
        )
        feature = write_preflight_feature_artifact_atomic(
            paths.feature_tensors,
            self.preflight_feature_run,
            plan=self.plan,
            preflight_contract=self.preflight_contract,
            feature_inputs=self.preflight_feature_inputs,
            materialization_contract_path=contract,
            execution_anchors=anchors,
            project_root=project,
        )
        feature_value = build_preflight_feature_report(
            plan=self.plan,
            preflight_contract=self.preflight_contract,
            run=self.preflight_feature_run,
            feature_inputs=self.preflight_feature_inputs,
            feature_artifact_path=paths.feature_tensors,
            materialization_contract_path=contract,
            execution_anchors=anchors,
            project_root=project,
        )
        feature_report = write_preflight_feature_report_atomic(
            paths.feature_report,
            feature_value,
            feature_artifact_path=paths.feature_tensors,
            plan=self.plan,
            preflight_contract=self.preflight_contract,
            feature_inputs=self.preflight_feature_inputs,
            materialization_contract_path=contract,
            execution_anchors=anchors,
            project_root=project,
        )
        evidence_value = build_preflight_evidence(
            label_report_path=paths.label_report,
            feature_artifact_path=paths.feature_tensors,
            feature_report_path=paths.feature_report,
            plan=self.plan,
            preflight_contract=self.preflight_contract,
            label_inputs=self.preflight_label_inputs,
            feature_inputs=self.preflight_feature_inputs,
            materialization_contract_path=contract,
            execution_anchors=anchors,
            project_root=project,
        )
        evidence = write_preflight_evidence_atomic(
            paths.tracked_evidence,
            evidence_value,
            label_report_path=paths.label_report,
            feature_artifact_path=paths.feature_tensors,
            feature_report_path=paths.feature_report,
            plan=self.plan,
            preflight_contract=self.preflight_contract,
            label_inputs=self.preflight_label_inputs,
            feature_inputs=self.preflight_feature_inputs,
            materialization_contract_path=contract,
            execution_anchors=anchors,
            project_root=project,
        )
        return paths, contract, anchors, label, feature, feature_report, evidence

    def test_round_trip_is_raw_free_exact_and_readiness_compatible(self) -> None:
        with TemporaryDirectory() as directory:
            project = Path(directory)
            paths, contract, anchors, label, feature, report = self._write_valid_pair(project)

            self.assertEqual(label.task_ids, self.shard.task_ids)
            self.assertEqual(
                (label.label_zero_count, label.label_one_count, label.unresolved_null_count),
                (10, 9, 1),
            )
            self.assertEqual(feature.hidden_shape, (20, 29, 2_048))
            self.assertEqual(report.artifact, feature)
            self.assertTrue(feature.all_finite)
            self.assertTrue(feature.all_rows_nonzero)
            self.assertEqual(len(feature.row_sha256), 20)

            with safe_open(
                str(paths.feature_tensors), framework="pt", device="cpu"
            ) as source:
                self.assertEqual(
                    set(source.keys()),
                    {"hidden_states", "input_token_counts", "layer_indices", "task_ids"},
                )
                self.assertIsNone(source.metadata())

            raw = paths.label_report.read_text(encoding="utf-8")
            for forbidden in (
                "decoded_text",
                '"prompt"',
                '"answer"',
                '"input_ids"',
                '"generated_token_ids"',
            ):
                self.assertNotIn(forbidden, raw)
            self.assertEqual(
                len(
                    load_verified_label_readiness_records(
                        paths.label_report,
                        plan=self.plan,
                        shard=self.shard,
                        label_inputs=self.label_inputs,
                        materialization_contract_path=contract,
                        execution_anchors=anchors,
                        project_root=project,
                    )
                ),
                20,
            )
            self.assertEqual(
                len(
                    load_verified_feature_readiness_records(
                        paths.feature_report,
                        feature_artifact_path=paths.feature_tensors,
                        plan=self.plan,
                        shard=self.shard,
                        feature_inputs=self.feature_inputs,
                        materialization_contract_path=contract,
                        execution_anchors=anchors,
                        project_root=project,
                    )
                ),
                20,
            )

    def test_label_candidate_rejects_raw_schema_and_preserves_existing(self) -> None:
        with TemporaryDirectory() as directory:
            project = Path(directory)
            paths, contract, anchors, *_ = self._write_valid_pair(project)
            original = paths.label_report.read_bytes()
            value = json.loads(original)
            value["observations"][0]["answer"] = "must never persist"

            with self.assertRaises(ProbeMaterializationArtifactError):
                write_label_shard_report_atomic(
                    paths.label_report,
                    value,
                    plan=self.plan,
                    shard=self.shard,
                    label_inputs=self.label_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                )
            self.assertEqual(paths.label_report.read_bytes(), original)
            self.assertEqual(
                list(paths.label_report.parent.glob("*.candidate.json")), []
            )

    def test_strict_label_types_order_source_status_and_hashes_fail(self) -> None:
        with TemporaryDirectory() as directory:
            project = Path(directory)
            paths, contract, anchors, *_ = self._write_valid_pair(project)
            baseline = json.loads(paths.label_report.read_text(encoding="utf-8"))
            changes = []
            changed = deepcopy(baseline)
            changed["observations"][0]["task_id"] = True
            changes.append(changed)
            changed = deepcopy(baseline)
            changed["observations"][0]["source_semantic_sha256"] = "0" * 64
            changes.append(changed)
            changed = deepcopy(baseline)
            changed["observations"][0]["status"] = "wrong_value"
            changes.append(changed)
            changed = deepcopy(baseline)
            changed["runtime"]["tasks"].reverse()
            changes.append(changed)
            changed = deepcopy(baseline)
            changed["semantic_sha256"] = "0" * 64
            changes.append(changed)

            for index, value in enumerate(changes):
                candidate = paths.label_report.with_name(f"invalid-{index}.json")
                candidate.write_text(json.dumps(value), encoding="utf-8")
                with self.subTest(index=index):
                    with self.assertRaises(ProbeMaterializationArtifactError):
                        verify_label_shard_report(
                            candidate,
                            plan=self.plan,
                            shard=self.shard,
                            label_inputs=self.label_inputs,
                            materialization_contract_path=contract,
                            execution_anchors=anchors,
                            project_root=project,
                        )

    def test_feature_verifier_rejects_dtype_shape_ids_metadata_nan_and_zero(self) -> None:
        with TemporaryDirectory() as directory:
            project = Path(directory)
            paths = self._paths(project)
            paths.feature_tensors.parent.mkdir(parents=True)
            contract, anchors = self._contract(project)
            baseline = _tensor_values(self.feature_run)
            variants: list[tuple[dict[str, torch.Tensor], dict[str, str] | None]] = []
            changed = dict(baseline)
            changed["hidden_states"] = baseline["hidden_states"].to(torch.float64)
            variants.append((changed, None))
            changed = dict(baseline)
            changed["hidden_states"] = baseline["hidden_states"][:, :-1, :].contiguous()
            variants.append((changed, None))
            changed = dict(baseline)
            changed["task_ids"] = baseline["task_ids"].flip(0)
            variants.append((changed, None))
            changed = {key: value.clone() for key, value in baseline.items()}
            changed["hidden_states"][0, 0, 0] = torch.nan
            variants.append((changed, None))
            changed = {key: value.clone() for key, value in baseline.items()}
            changed["hidden_states"][0].zero_()
            variants.append((changed, None))
            variants.append((baseline, {"forbidden": "metadata"}))

            for index, (tensors, metadata) in enumerate(variants):
                candidate = paths.feature_tensors.with_name(f"invalid-{index}.safetensors")
                if metadata is None:
                    save_file(tensors, str(candidate))
                else:
                    save_file(tensors, str(candidate), metadata=metadata)
                with self.subTest(index=index):
                    with self.assertRaises(ProbeMaterializationArtifactError):
                        verify_feature_shard_artifact(
                            candidate,
                            plan=self.plan,
                            shard=self.shard,
                            feature_inputs=self.feature_inputs,
                            materialization_contract_path=contract,
                            execution_anchors=anchors,
                            project_root=project,
                        )

    def test_invalid_feature_candidate_preserves_existing(self) -> None:
        with TemporaryDirectory() as directory:
            project = Path(directory)
            paths, contract, anchors, _, feature, _ = self._write_valid_pair(project)
            original = paths.feature_tensors.read_bytes()
            invalid = replace(
                self.feature_run,
                hidden_states=self.feature_run.hidden_states.to(torch.float64),
            )
            with self.assertRaises(ProbeMaterializationArtifactError):
                write_feature_shard_artifact_atomic(
                    paths.feature_tensors,
                    invalid,
                    plan=self.plan,
                    shard=self.shard,
                    feature_inputs=self.feature_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                )
            self.assertEqual(paths.feature_tensors.read_bytes(), original)
            invalid_observation = replace(
                self.feature_run,
                observations=(
                    replace(
                        self.feature_run.observations[0],
                        feature_values_sha256="0" * 64,
                    ),
                    *self.feature_run.observations[1:],
                ),
            )
            with self.assertRaisesRegex(
                ProbeMaterializationArtifactError, "observation hashes"
            ):
                write_feature_shard_artifact_atomic(
                    paths.feature_tensors,
                    invalid_observation,
                    plan=self.plan,
                    shard=self.shard,
                    feature_inputs=self.feature_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                )
            self.assertEqual(paths.feature_tensors.read_bytes(), original)
            self.assertEqual(
                verify_feature_shard_artifact(
                    paths.feature_tensors,
                    plan=self.plan,
                    shard=self.shard,
                    feature_inputs=self.feature_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                ),
                feature,
            )

    def test_semantic_hash_binds_contract_tensors_and_auxiliary_metadata(self) -> None:
        with TemporaryDirectory() as directory:
            project = Path(directory)
            paths, contract, anchors, _, feature, report = self._write_valid_pair(project)
            changed_contract = project / "changed-contract.json"
            changed_contract.write_text('{"contract_version":2}\n', encoding="utf-8")
            changed_context = verify_feature_shard_artifact(
                paths.feature_tensors,
                plan=self.plan,
                shard=self.shard,
                feature_inputs=self.feature_inputs,
                materialization_contract_path=changed_contract,
                execution_anchors={
                    **anchors,
                    "contract_sha256": sha256(
                        changed_contract.read_bytes()
                    ).hexdigest(),
                },
                project_root=project,
            )
            self.assertNotEqual(feature.semantic_sha256, changed_context.semantic_sha256)

            changed = deepcopy(
                json.loads(paths.feature_report.read_text(encoding="utf-8"))
            )
            changed["runtime"]["tasks"][0]["elapsed_seconds"] = 9.0
            candidate = paths.feature_report.with_name("changed-runtime.json")
            candidate.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(
                ProbeMaterializationArtifactError, "semantic hash"
            ):
                verify_feature_shard_report(
                    candidate,
                    feature_artifact_path=paths.feature_tensors,
                    plan=self.plan,
                    shard=self.shard,
                    feature_inputs=self.feature_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                )
            self.assertRegex(report.semantic_sha256, r"^[0-9a-f]{64}$")

    def test_paths_are_symlink_aware_local_and_collision_free(self) -> None:
        with TemporaryDirectory() as directory, TemporaryDirectory() as outside_dir:
            project = Path(directory)
            outside = Path(outside_dir)
            (project / ".gitignore").write_text(
                "/experiments/local/\n", encoding="utf-8"
            )
            local = project / "experiments/local/phase1g"
            local.mkdir(parents=True)
            (local / "escape").symlink_to(outside, target_is_directory=True)

            with self.assertRaisesRegex(
                ProbeMaterializationArtifactError, "escapes|symlink"
            ):
                resolve_phase1g_output_paths(
                    label_report=local / "escape/labels.json",
                    feature_tensors=local / "features.safetensors",
                    feature_report=local / "features.json",
                    project_root=project,
                )
            with self.assertRaisesRegex(
                ProbeMaterializationArtifactError, "collide"
            ):
                resolve_phase1g_output_paths(
                    label_report=local / "same.json",
                    feature_tensors=local / "features.safetensors",
                    feature_report=local / "same.json",
                    project_root=project,
                )
            with self.assertRaises(ProbeMaterializationArtifactError):
                resolve_phase1g_output_paths(
                    label_report=outside / "labels.json",
                    feature_tensors=local / "features.safetensors",
                    feature_report=local / "features.json",
                    project_root=project,
                )

    def test_resume_only_runs_absent_skips_current_and_fails_partial_or_stale(self) -> None:
        with TemporaryDirectory() as directory:
            project = Path(directory)
            paths = self._paths(project)
            contract, anchors = self._contract(project)
            self.assertEqual(
                check_label_shard_resume(
                    paths.label_report,
                    plan=self.plan,
                    shard=self.shard,
                    label_inputs=self.label_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                ).action,
                "run",
            )
            self.assertEqual(
                check_feature_shard_resume(
                    feature_artifact_path=paths.feature_tensors,
                    feature_report_path=paths.feature_report,
                    plan=self.plan,
                    shard=self.shard,
                    feature_inputs=self.feature_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                ).action,
                "run",
            )
            self._write_valid_pair(project)
            self.assertEqual(
                check_label_shard_resume(
                    paths.label_report,
                    plan=self.plan,
                    shard=self.shard,
                    label_inputs=self.label_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                ).action,
                "skip",
            )
            self.assertEqual(
                check_feature_shard_resume(
                    feature_artifact_path=paths.feature_tensors,
                    feature_report_path=paths.feature_report,
                    plan=self.plan,
                    shard=self.shard,
                    feature_inputs=self.feature_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                ).action,
                "skip",
            )

            paths.feature_report.unlink()
            with self.assertRaisesRegex(
                ProbeMaterializationStaleArtifactError, "partial"
            ):
                check_feature_shard_resume(
                    feature_artifact_path=paths.feature_tensors,
                    feature_report_path=paths.feature_report,
                    plan=self.plan,
                    shard=self.shard,
                    feature_inputs=self.feature_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                )

            contract.write_text('{"contract_version":99}\n', encoding="utf-8")
            with self.assertRaises(ProbeMaterializationStaleArtifactError):
                check_label_shard_resume(
                    paths.label_report,
                    plan=self.plan,
                    shard=self.shard,
                    label_inputs=self.label_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                )

    def test_exact15_preflight_three_files_and_tracked_evidence_round_trip(self) -> None:
        with TemporaryDirectory() as directory:
            project = Path(directory)
            (
                paths,
                contract,
                anchors,
                label,
                feature,
                feature_report,
                evidence,
            ) = self._write_preflight(project)
            self.assertEqual(label.task_ids, self.preflight_group.task_ids)
            self.assertEqual(feature.hidden_shape, (15, 29, 2_048))
            self.assertEqual(feature_report.artifact, feature)
            self.assertEqual(evidence.task_ids, self.preflight_group.task_ids)
            self.assertEqual(
                verify_preflight_label_report(
                    paths.label_report,
                    plan=self.plan,
                    preflight_contract=self.preflight_contract,
                    label_inputs=self.preflight_label_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                ),
                label,
            )
            self.assertEqual(
                verify_preflight_feature_artifact(
                    paths.feature_tensors,
                    plan=self.plan,
                    preflight_contract=self.preflight_contract,
                    feature_inputs=self.preflight_feature_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                ),
                feature,
            )
            self.assertEqual(
                verify_preflight_evidence(
                    paths.tracked_evidence,
                    label_report_path=paths.label_report,
                    feature_artifact_path=paths.feature_tensors,
                    feature_report_path=paths.feature_report,
                    plan=self.plan,
                    preflight_contract=self.preflight_contract,
                    label_inputs=self.preflight_label_inputs,
                    feature_inputs=self.preflight_feature_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                ),
                evidence,
            )
            self.assertEqual(
                check_preflight_resume(
                    label_report_path=paths.label_report,
                    feature_artifact_path=paths.feature_tensors,
                    feature_report_path=paths.feature_report,
                    evidence_path=paths.tracked_evidence,
                    plan=self.plan,
                    preflight_contract=self.preflight_contract,
                    label_inputs=self.preflight_label_inputs,
                    feature_inputs=self.preflight_feature_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                ).action,
                "skip",
            )
            with safe_open(
                str(paths.feature_tensors), framework="pt", device="cpu"
            ) as source:
                self.assertIsNone(source.metadata())
            evidence_value = json.loads(
                paths.tracked_evidence.read_text(encoding="utf-8")
            )
            sentinel = b'{"unrelated":true}\n'
            paths.tracked_evidence.write_bytes(sentinel)
            with self.assertRaisesRegex(
                ProbeMaterializationStaleArtifactError,
                "refusing to replace",
            ):
                write_preflight_evidence_atomic(
                    paths.tracked_evidence,
                    evidence_value,
                    label_report_path=paths.label_report,
                    feature_artifact_path=paths.feature_tensors,
                    feature_report_path=paths.feature_report,
                    plan=self.plan,
                    preflight_contract=self.preflight_contract,
                    label_inputs=self.preflight_label_inputs,
                    feature_inputs=self.preflight_feature_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                )
            self.assertEqual(paths.tracked_evidence.read_bytes(), sentinel)
            paths.tracked_evidence.unlink()
            with self.assertRaisesRegex(
                ProbeMaterializationStaleArtifactError, "partial"
            ):
                check_preflight_resume(
                    label_report_path=paths.label_report,
                    feature_artifact_path=paths.feature_tensors,
                    feature_report_path=paths.feature_report,
                    evidence_path=paths.tracked_evidence,
                    plan=self.plan,
                    preflight_contract=self.preflight_contract,
                    label_inputs=self.preflight_label_inputs,
                    feature_inputs=self.preflight_feature_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                )

    def test_state_machine_token_runtime_anchor_and_orphan_drift_fail_closed(self) -> None:
        with TemporaryDirectory() as directory:
            project = Path(directory)
            paths, contract, anchors, *_ = self._write_valid_pair(project)
            baseline = json.loads(paths.label_report.read_text(encoding="utf-8"))
            impossible = deepcopy(baseline)
            impossible["observations"][0]["rounds"][0].update(
                {
                    "parse_kind": "tool_call",
                    "reason_code": "valid_disabled_tool_call",
                }
            )
            impossible["observations"][0]["rejected_tool_call_attempts"] = 1
            candidate = paths.label_report.with_name("impossible-state.json")
            candidate.write_text(json.dumps(impossible), encoding="utf-8")
            with self.assertRaisesRegex(
                ProbeMaterializationArtifactError, "binary label requires"
            ):
                verify_label_shard_report(
                    candidate,
                    plan=self.plan,
                    shard=self.shard,
                    label_inputs=self.label_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                )

            drifted_inputs = replace(
                self.label_inputs,
                selected=(
                    replace(self.label_inputs.selected[0], input_ids_sha256="f" * 64),
                    *self.label_inputs.selected[1:],
                ),
            )
            with self.assertRaises(ProbeMaterializationArtifactError):
                verify_label_shard_report(
                    paths.label_report,
                    plan=self.plan,
                    shard=self.shard,
                    label_inputs=drifted_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                )

            cpu_run = replace(
                self.label_run,
                model_runtime=replace(
                    self.label_run.model_runtime,
                    parameter_devices=("cpu",),
                    floating_parameter_dtypes=("float32",),
                ),
            )
            with self.assertRaises(ProbeMaterializationArtifactError):
                build_label_shard_report(
                    plan=self.plan,
                    shard=self.shard,
                    run=cpu_run,
                    label_inputs=self.label_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                )

            anchor_path = project / EXPECTED_EXECUTION_ANCHOR_PATHS[0]
            original_anchor = anchor_path.read_bytes()
            anchor_path.write_text("drifted execution code\n", encoding="utf-8")
            with self.assertRaises(ProbeMaterializationStaleArtifactError):
                check_label_shard_resume(
                    paths.label_report,
                    plan=self.plan,
                    shard=self.shard,
                    label_inputs=self.label_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                )
            anchor_path.write_bytes(original_anchor)

            orphan = paths.label_report.parent / (
                f".{paths.label_report.name}.crash.candidate.json"
            )
            orphan.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(
                ProbeMaterializationStaleArtifactError, "orphan candidate"
            ):
                check_label_shard_resume(
                    paths.label_report,
                    plan=self.plan,
                    shard=self.shard,
                    label_inputs=self.label_inputs,
                    materialization_contract_path=contract,
                    execution_anchors=anchors,
                    project_root=project,
                )

    def test_phase1g_root_symlink_is_rejected(self) -> None:
        with TemporaryDirectory() as directory, TemporaryDirectory() as outside_dir:
            project = Path(directory)
            (project / ".gitignore").write_text(
                "/experiments/local/\n", encoding="utf-8"
            )
            local_parent = project / "experiments/local"
            local_parent.mkdir(parents=True)
            (local_parent / "phase1g").symlink_to(
                Path(outside_dir), target_is_directory=True
            )
            with self.assertRaisesRegex(
                ProbeMaterializationArtifactError, "symlink"
            ):
                resolve_phase1g_output_paths(
                    label_report=local_parent / "phase1g/labels.json",
                    feature_tensors=local_parent / "phase1g/features.safetensors",
                    feature_report=local_parent / "phase1g/features.json",
                    project_root=project,
                )

    def test_preflight_evidence_destination_is_exactly_allowlisted(self) -> None:
        with TemporaryDirectory() as directory:
            project = Path(directory)
            (project / ".gitignore").write_text(
                "/experiments/local/\n", encoding="utf-8"
            )
            local = project / "experiments/local/phase1g/preflight"
            unrelated = (
                project
                / "experiments/manifests/phase1g_probe_materialization_contract.v1.json"
            )
            unrelated.parent.mkdir(parents=True)
            sentinel = b'{"tracked_contract":true}\n'
            unrelated.write_bytes(sentinel)
            with self.assertRaisesRegex(
                ProbeMaterializationArtifactError, "fixed tracked destination"
            ):
                resolve_preflight_artifact_paths(
                    label_report=local / "labels.json",
                    feature_tensors=local / "features.safetensors",
                    feature_report=local / "features.json",
                    tracked_evidence=unrelated,
                    project_root=project,
                )
            self.assertEqual(unrelated.read_bytes(), sentinel)

if __name__ == "__main__":
    unittest.main()
