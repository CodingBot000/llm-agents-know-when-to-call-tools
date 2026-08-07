from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import agent_tool_reliability.datasets.probe_split as probe_split
import scripts.prepare_probe_split as probe_split_cli
from agent_tool_reliability.datasets.probe_split import (
    CATEGORY_ENVIRONMENTS,
    DEFAULT_SOURCE,
    DEVELOPMENT_SMOKE_IDS,
    DEVELOPMENT_SMOKE_SPLIT,
    EXPECTED_ASSIGNMENT_SHA256,
    EXPECTED_SPLIT_ID_SHA256,
    INDEX_VERSION,
    ProbeSourceContractError,
    ProbeSplitManifestError,
    ProbeSplitPolicy,
    TRAIN_SPLIT,
    VALIDATION_SPLIT,
    assert_probe_split_manifest_matches,
    build_environment_folds,
    build_prepared_probe_split,
    build_probe_split_assignments,
    environment_rank_sha256,
    load_and_verify_smoke_rows,
    prepare_probe_split_index,
    validate_probe_source_tasks,
    validate_probe_split_index,
    validate_probe_split_manifest_safety,
    verify_probe_split_index_file,
    write_probe_split_manifest,
)
from agent_tool_reliability.datasets.when2tool import (
    DIFFICULTY_ORDER,
    When2ToolTask,
    canonical_json_bytes,
    sha256_bytes,
    task_sha256,
)


# Changing an unused card-report field keeps the production split algorithm but
# disables fixed-source content checks. Unit fixtures remain fully synthetic and
# never reproduce an upstream instruction, answer, or row.
SYNTHETIC_POLICY = ProbeSplitPolicy(source_test_rows_card_reported=2_249)

EXPECTED_FOLDS = (
    ("CountingEnv", "DecodingEnv", "ListManipulationEnv"),
    ("StatisticsEnv", "HashEnv", "CodeExecutorEnv"),
    ("PrimeEnv", "HistoricalYearEnv", "RegexMatchEnv"),
    ("MatrixEnv", "RetrieverEnv", "DateTimeEnv"),
    ("CalculatorEnv", "GameRuleEnv", "ScheduleEnv"),
)

EXPECTED_ENVIRONMENT_RANKS = {
    "CountingEnv": "21d2fb44bbb62e6a437b3af07b0f7395859db42ace501f9d3f07e27dfae3f919",
    "StatisticsEnv": "4fb1dca6f2e83a62834d50f25595860648ff4cc2729794f7642873ea45edcd18",
    "PrimeEnv": "60f683cafaf491dd694ed8f0947e004f8713ab12f79d9157cc270c78534ab561",
    "MatrixEnv": "6921d0760313c2f41b61e9a0a2866f8fac858b8fe373f3f01ab7b7c9c7e8efd5",
    "CalculatorEnv": "bb4c33eadaa3b1336282029f03686837cbcc7ca1a5fad88a8b596b8e475ae860",
    "DecodingEnv": "045a207280e70276f7200b34157dc9837ced7afe93ffe0857f64e298c604e8fd",
    "HashEnv": "8fda05ae6051bbe55e879a3a89f0ed9dc22bb20e4d44c6cad7d024c577436cb4",
    "HistoricalYearEnv": "bd6d0e01be8dab480df6062728b199297098ec607c0c32a45ed39dbce4572641",
    "RetrieverEnv": "e34513ac3c34b7c20670898a41ce2d350858850800ba969c8696445ca2c916ee",
    "GameRuleEnv": "f75235dbeb7d408300fee18e46dc2e5499e6081984b3ec35fb88c1f0a83a7825",
    "ListManipulationEnv": "096729582f8e1d6cf7091f5f04dde2db6ffa72687f7cef4144f5e69b1271af49",
    "CodeExecutorEnv": "2fd5cd3e8b887464cc3c644b9fe62509923e4b713cd2f16070700018c482d1c0",
    "RegexMatchEnv": "4d444c94bcd63753a759daf22718271ea9382544a4cab3cf4b08de324e8baca2",
    "DateTimeEnv": "80a9c14b5a068652d7f65e83cc30db7282e12e924f21a144239d293f0379d0fe",
    "ScheduleEnv": "d674280ada2f4d2dc3de6c25b75ac3400426f987fd1559dc1caabffce31c3ff2",
}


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
                        instruction=f"synthetic instruction {task_id}",
                        env_name=environment,
                        tools=("synthetic_tool",),
                        parameters={"synthetic_id": task_id},
                        answer=f"synthetic answer {task_id}",
                        steps=(),
                        tags=("synthetic",),
                    )
                )
    return tuple(tasks)


def _smoke_hashes(tasks: tuple[When2ToolTask, ...]) -> dict[int, str]:
    by_id = {task.id: task for task in tasks}
    return {task_id: task_sha256(by_id[task_id]) for task_id in DEVELOPMENT_SMOKE_IDS}


def _minimal_assignments(assignments: object) -> list[dict[str, object]]:
    return [assignment.minimal_json_value() for assignment in assignments]


class ProbeSplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tasks = _synthetic_tasks()
        cls.smoke_hashes = _smoke_hashes(cls.tasks)
        cls.assignments = build_probe_split_assignments(
            cls.tasks,
            smoke_hashes=cls.smoke_hashes,
            policy=SYNTHETIC_POLICY,
        )
        cls.prepared = build_prepared_probe_split(
            cls.tasks,
            smoke_hashes=cls.smoke_hashes,
            predecessor_manifest_sha256="a" * 64,
            policy=SYNTHETIC_POLICY,
        )

    def test_category_rank_order_folds_and_hashes_match_frozen_contract(self) -> None:
        self.assertEqual(
            build_environment_folds(policy=SYNTHETIC_POLICY),
            EXPECTED_FOLDS,
        )
        category_by_environment = {
            environment: category
            for category, environments in CATEGORY_ENVIRONMENTS
            for environment in environments
        }
        observed = {
            environment: environment_rank_sha256(
                category_by_environment[environment],
                environment,
                revision=DEFAULT_SOURCE.revision,
                salt=SYNTHETIC_POLICY.salt,
            )
            for environment in category_by_environment
        }
        self.assertEqual(observed, EXPECTED_ENVIRONMENT_RANKS)

    def test_exact_900_assignment_counts_and_public_digests(self) -> None:
        counts = Counter(assignment.split for assignment in self.assignments)
        self.assertEqual(
            counts,
            Counter(
                {
                    TRAIN_SPLIT: 708,
                    VALIDATION_SPLIT: 180,
                    DEVELOPMENT_SMOKE_SPLIT: 12,
                }
            ),
        )
        minimal = _minimal_assignments(self.assignments)
        self.assertEqual(
            sha256_bytes(canonical_json_bytes(minimal)),
            EXPECTED_ASSIGNMENT_SHA256,
        )
        for split, expected_digest in EXPECTED_SPLIT_ID_SHA256.items():
            ids = [
                assignment.task_id
                for assignment in self.assignments
                if assignment.split == split
            ]
            self.assertEqual(
                sha256_bytes(canonical_json_bytes(ids)),
                expected_digest,
            )
        validation_environments = {
            assignment.environment
            for assignment in self.assignments
            if assignment.split == VALIDATION_SPLIT
        }
        self.assertEqual(validation_environments, set(EXPECTED_FOLDS[0]))

    def test_assignments_are_stable_under_source_row_shuffle(self) -> None:
        shuffled = list(self.tasks)
        random.Random(17).shuffle(shuffled)
        observed = build_probe_split_assignments(
            shuffled,
            smoke_hashes=self.smoke_hashes,
            policy=SYNTHETIC_POLICY,
        )
        self.assertEqual(observed, self.assignments)

    def test_assignment_roles_are_label_and_row_content_blind(self) -> None:
        changed = tuple(
            replace(
                task,
                instruction=f"different synthetic input {task.id}",
                answer=f"different synthetic target {task.id}",
            )
            for task in self.tasks
        )
        observed = build_probe_split_assignments(
            changed,
            smoke_hashes=_smoke_hashes(changed),
            policy=SYNTHETIC_POLICY,
        )
        self.assertEqual(
            _minimal_assignments(observed),
            _minimal_assignments(self.assignments),
        )

    def test_source_contract_rejects_id_grammar_and_environment_count_drift(self) -> None:
        bad_id = list(self.tasks)
        bad_id[0] = replace(bad_id[0], id=11_999)
        with self.assertRaisesRegex(ProbeSourceContractError, "ID grammar"):
            validate_probe_source_tasks(bad_id, policy=SYNTHETIC_POLICY)

        bad_environment = list(self.tasks)
        bad_environment[0] = replace(bad_environment[0], env_name="StatisticsEnv")
        with self.assertRaisesRegex(ProbeSourceContractError, "environment row count"):
            validate_probe_source_tasks(bad_environment, policy=SYNTHETIC_POLICY)

    def test_source_contract_rejects_semantic_duplicate(self) -> None:
        original = probe_split.task_sha256

        def colliding_hash(task: When2ToolTask) -> str:
            if task.id in (11_001, 11_002):
                return "0" * 64
            return original(task)

        with patch.object(probe_split, "task_sha256", side_effect=colliding_hash):
            with self.assertRaisesRegex(ProbeSourceContractError, "semantic rows"):
                validate_probe_source_tasks(self.tasks, policy=SYNTHETIC_POLICY)

    def test_source_contract_rejects_content_duplicate_even_with_distinct_ids(self) -> None:
        duplicate = list(self.tasks)
        first = duplicate[0]
        second = duplicate[1]
        duplicate[1] = replace(
            second,
            instruction=first.instruction,
            tools=first.tools,
            parameters=first.parameters,
            answer=first.answer,
            steps=first.steps,
            tags=first.tags,
        )
        with self.assertRaisesRegex(ProbeSourceContractError, "contents must be unique"):
            validate_probe_source_tasks(duplicate, policy=SYNTHETIC_POLICY)

    def test_policy_rejects_bool_or_invalid_fold_values(self) -> None:
        with self.assertRaisesRegex(ProbeSourceContractError, "exact non-negative integer"):
            ProbeSplitPolicy(selected_validation_fold=True)
        invalid = ProbeSplitPolicy(selected_validation_fold=5)
        with self.assertRaisesRegex(ProbeSourceContractError, "out of range"):
            build_probe_split_assignments(
                self.tasks,
                smoke_hashes=self.smoke_hashes,
                policy=invalid,
            )

    def test_smoke_hash_join_rejects_missing_and_changed_hashes(self) -> None:
        missing = dict(self.smoke_hashes)
        missing.pop(DEVELOPMENT_SMOKE_IDS[-1])
        with self.assertRaisesRegex(ProbeSourceContractError, "key set"):
            build_probe_split_assignments(
                self.tasks,
                smoke_hashes=missing,
                policy=SYNTHETIC_POLICY,
            )

        changed = dict(self.smoke_hashes)
        changed[DEVELOPMENT_SMOKE_IDS[0]] = "f" * 64
        with self.assertRaisesRegex(ProbeSourceContractError, "semantic hash differs"):
            build_probe_split_assignments(
                self.tasks,
                smoke_hashes=changed,
                policy=SYNTHETIC_POLICY,
            )

    def test_smoke_manifest_loader_performs_exact_id_hash_join(self) -> None:
        by_id = {task.id: task for task in self.tasks}
        value = {
            "source": {
                "repo_id": DEFAULT_SOURCE.repo_id,
                "revision": DEFAULT_SOURCE.revision,
                "config": DEFAULT_SOURCE.config,
                "split": DEFAULT_SOURCE.split,
            },
            "selection": {
                "selected_ids": list(DEVELOPMENT_SMOKE_IDS),
                "selected_rows": [
                    {
                        "id": task_id,
                        "difficulty": by_id[task_id].difficulty,
                        "semantic_sha256": task_sha256(by_id[task_id]),
                    }
                    for task_id in DEVELOPMENT_SMOKE_IDS
                ],
            },
        }
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "smoke.json"
            path.write_text(json.dumps(value), encoding="utf-8")
            hashes, digest = load_and_verify_smoke_rows(path, self.tasks)
            self.assertEqual(hashes, self.smoke_hashes)
            self.assertRegex(digest, r"^[0-9a-f]{64}$")

            value["selection"]["selected_rows"][0]["semantic_sha256"] = "f" * 64
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(ProbeSourceContractError, "semantic join"):
                load_and_verify_smoke_rows(path, self.tasks)

    def test_manifest_records_reference_local_null_and_readiness_boundaries(self) -> None:
        manifest = self.prepared.manifest
        self.assertEqual(
            manifest["reference_track"],
            {
                "artifact_namespace": "official_as_coded",
                "card_reported_source_test_rows": (
                    SYNTHETIC_POLICY.source_test_rows_card_reported
                ),
                "fixed_code_revision": (
                    "66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c"
                ),
                "fixed_code_repository": "Trustworthy-ML-Lab/when2tool",
                "governed_by_this_assignment": False,
                "known_upstream_all_layer_scaler_contract_issue": True,
                "label_contract": {
                    "explicit_generation_seed_in_fixed_runner": False,
                    "label_generation_passes_per_split_in_fixed_pipeline": 1,
                    "missing_or_backend_failed_output_is_not_a_valid_label_row": True,
                    "null_label_representable": False,
                    "scored_correct_direct_no_tool_answer": 0,
                    "scored_non_correct_output": 1,
                },
                "locally_verified_source_train_rows": 900,
                "name": "official_as_coded",
                "validation_split": "none",
            },
        )
        independent = manifest["independent_track"]
        self.assertEqual(
            independent["artifact_namespace"],
            "project_independent_validation_v1",
        )
        self.assertIs(independent["label_blind"], True)
        self.assertEqual(
            independent["label_blind_definition"],
            (
                "role assignment does not use model-derived label values; 12 rows "
                "whose labels were previously observed are quarantined as development_smoke"
            ),
        )
        self.assertEqual(
            independent["selection_role"],
            {
                "not_an_unbiased_ood_evaluation": True,
                "reason": (
                    "validation environments may influence model and threshold selection"
                ),
                "used_for_model_selection": True,
            },
        )
        self.assertEqual(
            independent["null_policy"],
            {
                "exclude_from_binary_fit_and_metrics": True,
                "preserve_original_split": True,
                "reassign_or_backfill": False,
                "report_coverage_after_materialization": True,
            },
        )
        self.assertEqual(
            manifest["readiness"],
            {
                "full_split_features_materialized": False,
                "full_split_labels_materialized": False,
                "probe_training_allowed": False,
                "reason": (
                    "split assignment only; labels and features for all 900 assigned "
                    "source rows are not materialized"
                ),
            },
        )
        self.assertEqual(
            manifest["processed_index"]["tracking_policy"],
            "forbidden",
        )

    def test_index_schema_rejects_bool_integer_drift_and_raw_fields(self) -> None:
        for mutation in ("version", "id", "fold", "row_count"):
            value = deepcopy(self.prepared.index_value)
            if mutation == "version":
                value["index_version"] = True
            elif mutation == "id":
                value["assignments"][0]["id"] = True
            elif mutation == "fold":
                value["assignments"][0]["environment_fold"] = False
            else:
                value["summary"]["row_count"] = True
            with self.subTest(mutation=mutation):
                with self.assertRaises(ProbeSplitManifestError):
                    validate_probe_split_index(value, policy=SYNTHETIC_POLICY)

        raw = deepcopy(self.prepared.index_value)
        raw["assignments"][0]["answer"] = "synthetic forbidden raw field"
        with self.assertRaisesRegex(ProbeSplitManifestError, "schema"):
            validate_probe_split_index(raw, policy=SYNTHETIC_POLICY)

        extra_source = deepcopy(self.prepared.index_value)
        extra_source["source"]["instruction"] = "synthetic forbidden raw field"
        with self.assertRaisesRegex(ProbeSplitManifestError, "source identity"):
            validate_probe_split_index(extra_source, policy=SYNTHETIC_POLICY)

        extra_summary = deepcopy(self.prepared.index_value)
        extra_summary["summary"]["unexpected"] = 1
        with self.assertRaisesRegex(ProbeSplitManifestError, "summary"):
            validate_probe_split_index(extra_summary, policy=SYNTHETIC_POLICY)

        wrong_role = deepcopy(self.prepared.index_value)
        wrong_role["assignments"][0]["split"] = VALIDATION_SPLIT
        with self.assertRaisesRegex(ProbeSplitManifestError, "role differs"):
            validate_probe_split_index(wrong_role, policy=SYNTHETIC_POLICY)

    def test_manifest_safety_rejects_bool_version_and_forbidden_raw_fields(self) -> None:
        wrong_version = deepcopy(self.prepared.manifest)
        wrong_version["manifest_version"] = True
        with self.assertRaisesRegex(ProbeSplitManifestError, "version"):
            validate_probe_split_manifest_safety(wrong_version)

        for forbidden_key in ("instruction", "answer", "hidden_states", "tools"):
            value = deepcopy(self.prepared.manifest)
            value["independent_track"]["unexpected"] = {
                forbidden_key: "synthetic"
            }
            with self.subTest(forbidden_key=forbidden_key):
                with self.assertRaisesRegex(ProbeSplitManifestError, "forbidden raw field"):
                    validate_probe_split_manifest_safety(value)

    def test_manifest_match_uses_canonical_bytes_not_python_numeric_equality(self) -> None:
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.json"
            equivalent = deepcopy(self.prepared.manifest)
            path.write_text(
                json.dumps(equivalent, ensure_ascii=False, sort_keys=False),
                encoding="utf-8",
            )
            assert_probe_split_manifest_matches(path, self.prepared.manifest)

            equivalent["manifest_version"] = True
            self.assertEqual(equivalent["manifest_version"], 1)
            path.write_text(json.dumps(equivalent), encoding="utf-8")
            with self.assertRaisesRegex(ProbeSplitManifestError, "differs"):
                assert_probe_split_manifest_matches(path, self.prepared.manifest)

    def test_prepare_and_verify_index_are_exact_and_detect_corruption(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_path = root / "manifest.json"
            index_path = root / "processed/index.json"
            write_probe_split_manifest(manifest_path, self.prepared.manifest)
            prepare_probe_split_index(
                self.prepared,
                manifest_path=manifest_path,
                index_path=index_path,
            )
            self.assertEqual(index_path.read_bytes(), self.prepared.index_bytes)
            verify_probe_split_index_file(
                self.prepared,
                manifest_path=manifest_path,
                index_path=index_path,
            )

            index_path.write_bytes(self.prepared.index_bytes + b" ")
            with self.assertRaisesRegex(ProbeSplitManifestError, "index differs"):
                verify_probe_split_index_file(
                    self.prepared,
                    manifest_path=manifest_path,
                    index_path=index_path,
                )

    def test_prepare_rejects_manifest_index_path_collision(self) -> None:
        with TemporaryDirectory() as temporary:
            collision = Path(temporary) / "collision.json"
            write_probe_split_manifest(collision, self.prepared.manifest)
            with self.assertRaisesRegex(ProbeSplitManifestError, "must be distinct"):
                prepare_probe_split_index(
                    self.prepared,
                    manifest_path=collision,
                    index_path=collision,
                )
            self.assertEqual(
                json.loads(collision.read_text(encoding="utf-8")),
                self.prepared.manifest,
            )

    def test_cli_output_paths_are_contained_and_symlink_aware(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest_root = root / "data/manifests"
            index_root = root / "data/processed/when2tool"
            outside = root / "outside"
            manifest_root.mkdir(parents=True)
            index_root.mkdir(parents=True)
            outside.mkdir()

            def args(*, manifest: Path, index: Path) -> argparse.Namespace:
                return argparse.Namespace(
                    manifest=manifest,
                    predecessor_manifest=root / "predecessor.json",
                    notice=root / "notice.md",
                    index=index,
                )

            valid = args(
                manifest=manifest_root / "split.json",
                index=index_root / "split.json",
            )
            with (
                patch.object(probe_split_cli, "MANIFEST_ROOT", manifest_root),
                patch.object(probe_split_cli, "INDEX_ROOT", index_root),
            ):
                probe_split_cli._validate_cli_paths(valid)

                with self.assertRaisesRegex(
                    ProbeSplitManifestError,
                    "manifest path must resolve below",
                ):
                    probe_split_cli._validate_cli_paths(
                        args(
                            manifest=root / "README.md",
                            index=index_root / "split.json",
                        )
                    )

                with self.assertRaisesRegex(
                    ProbeSplitManifestError,
                    "index path must resolve below",
                ):
                    probe_split_cli._validate_cli_paths(
                        args(
                            manifest=manifest_root / "split.json",
                            index=root / "README.md",
                        )
                    )

                escape = index_root / "escape"
                escape.symlink_to(outside, target_is_directory=True)
                with self.assertRaisesRegex(
                    ProbeSplitManifestError,
                    "index path must resolve below",
                ):
                    probe_split_cli._validate_cli_paths(
                        args(
                            manifest=manifest_root / "split.json",
                            index=escape / "split.json",
                        )
                    )


if __name__ == "__main__":
    unittest.main()
