from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import scripts.prepare_probe_materialization as materialization_cli
import agent_tool_reliability.evaluation.probe_materialization_contract as contract_module
from agent_tool_reliability.datasets.probe_materialization import (
    ProbeMaterializationPlan,
    ProbeMaterializationRow,
)
from agent_tool_reliability.models.provenance import (
    canonical_json_bytes,
    sha256_bytes,
)
from agent_tool_reliability.models.qwen3_probe_materialization import (
    ProbeInputItem,
    ProbeInputPair,
    ProbeInputSummary,
)
from agent_tool_reliability.evaluation.probe_materialization_contract import (
    CONTRACT_SCOPE,
    ProbeMaterializationContractError,
    assert_probe_materialization_contract_matches,
    validate_probe_materialization_contract_safety,
    write_probe_materialization_contract_atomic,
)
from agent_tool_reliability.models.provenance import load_strict_json


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACKED_CONTRACT = (
    PROJECT_ROOT
    / "configs/materialization/qwen3_1_7b_single_hop900.v1.json"
)


class ProbeMaterializationContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = load_strict_json(TRACKED_CONTRACT)

    def test_tracked_contract_is_raw_free_and_fixes_full_inventory(self) -> None:
        validate_probe_materialization_contract_safety(self.contract)
        self.assertEqual(self.contract["scope"], CONTRACT_SCOPE)
        self.assertEqual(self.contract["source"]["row_count"], 900)
        self.assertIs(self.contract["source"]["official_test_rows_accessed"], False)
        self.assertEqual(self.contract["local_protocol"]["environment_count"], 15)
        self.assertEqual(self.contract["local_protocol"]["tool_count"], 33)
        self.assertEqual(self.contract["sharding"]["shard_count"], 45)
        self.assertEqual(len(self.contract["preflight"]["task_ids"]), 15)
        self.assertEqual(
            self.contract["preflight"]["difficulty_counts"],
            {"easy": 5, "medium": 5, "hard": 5},
        )
        self.assertEqual(self.contract["tokenization"]["label"]["row_count"], 900)
        self.assertEqual(self.contract["tokenization"]["feature"]["row_count"], 900)
        self.assertNotIn("selected", self.contract["tokenization"]["label"])
        self.assertNotIn("selected", self.contract["tokenization"]["feature"])
        self.assertTrue(self.contract["tokenization"]["per_row_metadata_persisted"] is False)
        self.assertTrue(self.contract["sharding"]["per_row_inventory_persisted"] is False)
        self.assertTrue(
            all("task_ids" not in shard for shard in self.contract["sharding"]["shards"])
        )

    def test_implementation_hash_inventory_is_exact_and_aggregate_bound(self) -> None:
        files = self.contract["implementation"]["files"]
        self.assertEqual(set(files), set(materialization_cli.IMPLEMENTATION_PATHS))
        changed = deepcopy(self.contract)
        first = next(iter(changed["implementation"]["files"]))
        changed["implementation"]["files"][first] = "0" * 64
        with self.assertRaisesRegex(
            ProbeMaterializationContractError, "implementation hashes"
        ):
            validate_probe_materialization_contract_safety(changed)
        changed = deepcopy(self.contract)
        first = next(iter(changed["implementation"]["files"]))
        changed["implementation"]["files"][first] = 1
        with self.assertRaisesRegex(
            ProbeMaterializationContractError, "implementation hashes"
        ):
            validate_probe_materialization_contract_safety(changed)

    def test_input_summary_recomputation_rejects_typed_and_digest_drift(self) -> None:
        plan, inputs = self._synthetic_input_contract()
        contract_module._validate_input_pair(plan, inputs)

        first = inputs.label.selected[0]
        for changed_item in (
            replace(first, token_count=True),
            replace(first, source_semantic_sha256="f" * 64),
            replace(first, input_ids_sha256=1),
        ):
            selected = (changed_item, *inputs.label.selected[1:])
            changed_summary = replace(
                inputs.label,
                selected=selected,
                aggregate_sha256=sha256_bytes(
                    canonical_json_bytes([item.to_dict() for item in selected])
                ),
            )
            with self.assertRaises(ProbeMaterializationContractError):
                contract_module._validate_input_pair(
                    plan,
                    replace(inputs, label=changed_summary),
                )

        with self.assertRaisesRegex(
            ProbeMaterializationContractError, "tokenization contract"
        ):
            contract_module._validate_input_pair(
                plan,
                replace(
                    inputs,
                    label=replace(inputs.label, aggregate_sha256="0" * 64),
                ),
            )

    def test_forbidden_raw_field_is_rejected_recursively(self) -> None:
        changed = deepcopy(self.contract)
        changed["source"]["instruction"] = "must-not-persist"
        with self.assertRaisesRegex(
            ProbeMaterializationContractError, "forbidden keys"
        ):
            validate_probe_materialization_contract_safety(changed)

    def test_extra_top_level_field_and_bool_version_are_rejected(self) -> None:
        changed = deepcopy(self.contract)
        changed["extra"] = False
        with self.assertRaisesRegex(
            ProbeMaterializationContractError, "top-level schema"
        ):
            validate_probe_materialization_contract_safety(changed)
        changed = deepcopy(self.contract)
        changed["contract_version"] = True
        with self.assertRaisesRegex(
            ProbeMaterializationContractError, "identity"
        ):
            validate_probe_materialization_contract_safety(changed)

    def test_test_access_and_persistence_drift_are_rejected(self) -> None:
        changed = deepcopy(self.contract)
        changed["source"]["official_test_rows_accessed"] = True
        with self.assertRaisesRegex(
            ProbeMaterializationContractError, "test access"
        ):
            validate_probe_materialization_contract_safety(changed)
        changed = deepcopy(self.contract)
        changed["persistence"]["decoded_outputs_persisted"] = True
        with self.assertRaisesRegex(
            ProbeMaterializationContractError, "persistence"
        ):
            validate_probe_materialization_contract_safety(changed)

    def test_atomic_writer_and_exact_match(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "contract.json"
            write_probe_materialization_contract_atomic(path, self.contract)
            assert_probe_materialization_contract_matches(path, self.contract)
            original = path.read_bytes()
            changed = deepcopy(self.contract)
            changed["source"]["instruction"] = "forbidden"
            with self.assertRaises(ProbeMaterializationContractError):
                write_probe_materialization_contract_atomic(path, changed)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(path.parent.glob("*.candidate")), [])

    def test_exact_match_rejects_canonical_content_drift(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "contract.json"
            write_probe_materialization_contract_atomic(path, self.contract)
            changed = deepcopy(self.contract)
            changed["preflight"]["required_before_full_run"] = False
            with self.assertRaisesRegex(
                ProbeMaterializationContractError, "tracked.*differs"
            ):
                assert_probe_materialization_contract_matches(path, changed)

    def test_cli_only_accepts_the_fixed_protocol_path(self) -> None:
        materialization_cli._validate_protocol_path(
            materialization_cli.DEFAULT_PROTOCOL
        )
        with self.assertRaisesRegex(ValueError, "fixed contract path"):
            materialization_cli._validate_protocol_path(
                materialization_cli.DEFAULT_PROTOCOL.with_name("README.md")
            )
        with self.assertRaisesRegex(ValueError, "must remain below"):
            materialization_cli._validate_protocol_path(
                materialization_cli.PROJECT_ROOT / "README.md"
            )

    @staticmethod
    def _synthetic_input_contract() -> tuple[
        ProbeMaterializationPlan,
        ProbeInputPair,
    ]:
        rows = tuple(
            ProbeMaterializationRow(
                task_id=index,
                environment="SyntheticEnv",
                category="synthetic",
                difficulty="easy",
                split="train",
                source_semantic_sha256=f"{index:064x}",
            )
            for index in range(1, 901)
        )
        plan = ProbeMaterializationPlan(
            rows=rows,
            shards=(),
            assignment_sha256="a" * 64,
            source_rows_sha256="b" * 64,
            plan_sha256="c" * 64,
        )
        items = tuple(
            ProbeInputItem(
                task_id=row.task_id,
                source_semantic_sha256=row.source_semantic_sha256,
                token_count=2,
                last_token_index=1,
                last_token_id=271,
                input_ids_sha256=f"{row.task_id + 1_000:064x}",
            )
            for row in rows
        )

        def summary(kind: str) -> ProbeInputSummary:
            return ProbeInputSummary(
                kind=kind,
                selected=items,
                aggregate_sha256=sha256_bytes(
                    canonical_json_bytes([item.to_dict() for item in items])
                ),
                total_tokens=1_800,
                min_tokens=2,
                max_tokens=2,
            )

        return plan, ProbeInputPair(
            label=summary("label"),
            feature=summary("feature"),
        )


if __name__ == "__main__":
    unittest.main()
