from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock
import warnings

import pyarrow as pa
import pyarrow.parquet as pq

from agent_tool_reliability.evaluation import (
    probe_official_test_source_index_v2 as runner,
)


def _rows() -> list[dict[str, object]]:
    pairs = [
        ("SyntheticAlpha", difficulty)
        for difficulty in ("easy", "medium", "hard")
    ] + [
        ("SyntheticBeta", difficulty)
        for difficulty in ("easy", "medium", "hard")
    ]
    return [
        {
            "id": index + 1,
            "difficulty": difficulty,
            "multi_step": False,
            "instruction": f"synthetic instruction {index}",
            "env_name": environment,
            "tools": json.dumps(["synthetic_tool"]),
            "parameters": json.dumps({"value": index}),
            "answer": f"synthetic answer {index}",
            "steps": json.dumps([]),
            "tags": json.dumps(["synthetic"]),
        }
        for index, (environment, difficulty) in enumerate(pairs)
    ]


def _schema() -> pa.Schema:
    return pa.schema(
        [
            ("id", pa.int64()),
            ("difficulty", pa.string()),
            ("multi_step", pa.bool_()),
            ("instruction", pa.string()),
            ("env_name", pa.string()),
            ("tools", pa.string()),
            ("parameters", pa.string()),
            ("answer", pa.string()),
            ("steps", pa.string()),
            ("tags", pa.string()),
        ]
    )


class SyntheticFixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.source = root / "synthetic.parquet"
        pq.write_table(pa.Table.from_pylist(_rows(), schema=_schema()), self.source)
        payload = self.source.read_bytes()
        self.paths = runner.SourceIndexPaths.synthetic_fixture(root, self.source)
        self.policy = runner.SourceIndexPolicy.synthetic(
            expected_rows=6,
            expected_environments=("SyntheticAlpha", "SyntheticBeta"),
            expected_difficulty_counts={"easy": 2, "hard": 2, "medium": 2},
            category_environments={
                "synthetic_category": ("SyntheticAlpha", "SyntheticBeta")
            },
            expected_blob_sha256=hashlib.sha256(payload).hexdigest(),
            expected_blob_size=len(payload),
        )
        self.reader_calls = 0

    def read(self, path: Path) -> pa.Table:
        self.reader_calls += 1
        if path != self.source:
            raise AssertionError("synthetic reader received a different path")
        return pq.read_table(path)

    def run(self, **kwargs: object) -> runner.SourceIndexTransactionSummary:
        return runner.run_synthetic_source_index_transaction(
            paths=self.paths,
            policy=self.policy,
            table_reader=self.read,
            **kwargs,
        )


class OfficialTestSourceIndexV2Tests(unittest.TestCase):
    def test_import_surface_is_pyarrow_free_in_fresh_process(self) -> None:
        import subprocess
        import sys

        code = (
            "import json,sys; "
            "from agent_tool_reliability.evaluation import "
            "probe_official_test_source_index_v2; "
            "print(json.dumps(sorted(x for x in sys.modules if "
            "x == 'pyarrow' or x.startswith('pyarrow.') or "
            "x == 'agent_tool_reliability.datasets.when2tool')))"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=runner.PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(json.loads(completed.stdout), [])

    def test_success_marker_precedes_reader_and_skip_is_row_free(self) -> None:
        with TemporaryDirectory() as temporary:
            fixture = SyntheticFixture(Path(temporary))

            def reader(path: Path) -> pa.Table:
                self.assertTrue(fixture.paths.attempt_marker.is_file())
                return fixture.read(path)

            first = runner.run_synthetic_source_index_transaction(
                paths=fixture.paths,
                policy=fixture.policy,
                table_reader=reader,
            )
            self.assertEqual(first.action, "run")
            self.assertEqual(first.report.outcome_kind, "source-index-passed")
            self.assertTrue(first.row_access_performed)
            self.assertTrue(first.source_index_built)
            self.assertEqual(fixture.reader_calls, 1)
            self.assertEqual(
                {item.name for item in fixture.paths.final_directory.iterdir()},
                {runner.INDEX_FILE_NAME, runner.REPORT_FILE_NAME},
            )
            index = json.loads(fixture.paths.final_index.read_text())
            evidence = json.loads(fixture.paths.tracked_evidence.read_text())
            self.assertEqual(
                evidence["index_reference"]["semantic_sha256"],
                index["semantic_sha256"],
            )
            second = runner.run_synthetic_source_index_transaction(
                paths=fixture.paths,
                policy=fixture.policy,
                table_reader=lambda _path: self.fail("skip reread Parquet"),
            )
            self.assertEqual(second.action, "skip")
            self.assertFalse(second.row_access_performed)
            self.assertFalse(second.source_index_built)

    def test_first_warning_is_terminal_at_every_operation(self) -> None:
        for target in runner.SourceIndexOperation:
            with self.subTest(operation=target.value), TemporaryDirectory() as temporary:
                fixture = SyntheticFixture(Path(temporary))
                observed: list[str] = []

                def observer(operation: runner.SourceIndexOperation) -> None:
                    observed.append(operation.value)
                    if operation is target:
                        warnings.warn(
                            f"synthetic terminal warning at {operation.value}",
                            RuntimeWarning,
                            stacklevel=1,
                        )

                result = fixture.run(observer=observer)
                self.assertEqual(result.report.outcome_kind, "warning-captured")
                report = json.loads(fixture.paths.final_report.read_text())
                self.assertEqual(report["outcome"]["warning_count"], 1)
                self.assertEqual(
                    report["outcome"]["warning"]["operation"], target.value
                )
                target_index = list(runner.SourceIndexOperation).index(target)
                self.assertEqual(len(observed), target_index + 1)
                self.assertEqual(
                    {item.name for item in fixture.paths.final_directory.iterdir()},
                    {runner.REPORT_FILE_NAME},
                )

    def test_stacklevel_display_origin_is_captured(self) -> None:
        with TemporaryDirectory() as temporary:
            fixture = SyntheticFixture(Path(temporary))

            def helper() -> None:
                warnings.warn("stacklevel sentinel", RuntimeWarning, stacklevel=2)

            def observer(operation: runner.SourceIndexOperation) -> None:
                if operation is runner.SourceIndexOperation.VERIFIED_BLOB_VALIDATION:
                    helper()

            fixture.run(observer=observer)
            warning = json.loads(fixture.paths.final_report.read_text())["outcome"][
                "warning"
            ]
            self.assertEqual(warning["message"], "stacklevel sentinel")
            self.assertIn("test_probe_official_test_source_index_v2.py", warning["source_path"])
            self.assertGreater(warning["source_line"], 0)

    def test_base_exception_after_marker_blocks_retry_and_preserves_candidate(self) -> None:
        with TemporaryDirectory() as temporary:
            fixture = SyntheticFixture(Path(temporary))

            def crash(_operation: runner.SourceIndexOperation) -> None:
                raise KeyboardInterrupt("synthetic crash")

            with self.assertRaises(KeyboardInterrupt):
                fixture.run(observer=crash)
            self.assertTrue(fixture.paths.attempt_marker.is_file())
            marker_bytes = fixture.paths.attempt_marker.read_bytes()
            with self.assertRaises(runner.SourceIndexRunnerError):
                fixture.run()
            self.assertEqual(fixture.paths.attempt_marker.read_bytes(), marker_bytes)
            self.assertEqual(fixture.reader_calls, 0)

    def test_final_without_evidence_recovers_without_reader(self) -> None:
        with TemporaryDirectory() as temporary:
            fixture = SyntheticFixture(Path(temporary))

            def stop_after_report() -> None:
                raise KeyboardInterrupt("synthetic post-publish crash")

            with self.assertRaises(KeyboardInterrupt):
                fixture.run(after_report_published=stop_after_report)
            self.assertTrue(fixture.paths.final_report.is_file())
            self.assertFalse(fixture.paths.tracked_evidence.exists())
            calls = fixture.reader_calls
            recovered = runner.run_synthetic_source_index_transaction(
                paths=fixture.paths,
                policy=fixture.policy,
                table_reader=lambda _path: self.fail("recovery reread Parquet"),
            )
            self.assertEqual(recovered.action, "finalize_evidence")
            self.assertFalse(recovered.row_access_performed)
            self.assertEqual(fixture.reader_calls, calls)

    def test_wrong_schema_is_terminal_failure_not_partial_success(self) -> None:
        with TemporaryDirectory() as temporary:
            fixture = SyntheticFixture(Path(temporary))
            wrong = pa.Table.from_pylist(
                [{**row, "id": str(row["id"])} for row in _rows()]
            )
            result = runner.run_synthetic_source_index_transaction(
                paths=fixture.paths,
                policy=fixture.policy,
                table_reader=lambda _path: wrong,
            )
            self.assertEqual(
                result.report.outcome_kind, "operation-failed-without-warning"
            )
            self.assertFalse(result.source_index_built)
            outcome = json.loads(fixture.paths.final_report.read_text())["outcome"]
            self.assertEqual(
                outcome["error"]["operation"],
                runner.SourceIndexOperation.PARQUET_SCHEMA_AND_NULL_VALIDATION.value,
            )

    def test_duplicate_id_and_multi_step_are_terminal_failures(self) -> None:
        for mutation in ("duplicate", "multi_step"):
            with self.subTest(mutation=mutation), TemporaryDirectory() as temporary:
                fixture = SyntheticFixture(Path(temporary))
                rows = _rows()
                if mutation == "duplicate":
                    rows[1]["id"] = rows[0]["id"]
                else:
                    rows[0]["multi_step"] = True
                table = pa.Table.from_pylist(rows, schema=_schema())
                result = runner.run_synthetic_source_index_transaction(
                    paths=fixture.paths,
                    policy=fixture.policy,
                    table_reader=lambda _path: table,
                )
                self.assertEqual(
                    result.report.outcome_kind,
                    "operation-failed-without-warning",
                )
                outcome = json.loads(fixture.paths.final_report.read_text())["outcome"]
                self.assertEqual(
                    outcome["error"]["operation"],
                    runner.SourceIndexOperation.DATASET_INVARIANT_VALIDATION.value,
                )

    def test_evidence_is_raw_free_and_rehashed_raw_injection_rejects(self) -> None:
        with TemporaryDirectory() as temporary:
            fixture = SyntheticFixture(Path(temporary))
            fixture.run()
            evidence = json.loads(fixture.paths.tracked_evidence.read_text())
            encoded = json.dumps(evidence, sort_keys=True)
            for forbidden in (
                "instruction",
                "answer",
                "task_ids",
                "raw_rows",
            ):
                self.assertNotIn(forbidden, encoded)
            forged = copy.deepcopy(evidence)
            forged["outcome"]["raw_rows"] = ["RAW SECRET"]
            forged["semantic_sha256"] = runner.contract.semantic_sha256(forged)
            fixture.paths.tracked_evidence.write_bytes(runner._json_bytes(forged))
            with self.assertRaises(runner.SourceIndexRunnerError):
                runner.verify_source_index_evidence(
                    paths=fixture.paths,
                    expected_execution=runner.synthetic_source_index_execution_fixture(),
                    contract_file_sha256=runner.EXPECTED_CONTRACT_SHA256,
                    input_anchors={
                        "synthetic_fixture": dict(fixture.policy.source_reference)
                    },
                    policy=fixture.policy,
                )

    def test_structural_verify_never_parses_local_index(self) -> None:
        with TemporaryDirectory() as temporary:
            fixture = SyntheticFixture(Path(temporary))
            fixture.run()
            with mock.patch.object(
                runner,
                "validate_source_index_value",
                side_effect=AssertionError("structural verify parsed local rows"),
            ):
                summary = runner.verify_source_index_evidence(
                    paths=fixture.paths,
                    expected_execution=runner.synthetic_source_index_execution_fixture(),
                    contract_file_sha256=runner.EXPECTED_CONTRACT_SHA256,
                    input_anchors={
                        "synthetic_fixture": dict(fixture.policy.source_reference)
                    },
                    policy=fixture.policy,
                )
            self.assertEqual(summary.report.outcome_kind, "source-index-passed")

    def test_index_tamper_and_extra_final_inventory_reject(self) -> None:
        with TemporaryDirectory() as temporary:
            fixture = SyntheticFixture(Path(temporary))
            fixture.run()
            fixture.paths.final_index.write_bytes(
                fixture.paths.final_index.read_bytes() + b"\n"
            )
            with self.assertRaises(runner.SourceIndexRunnerError):
                runner.verify_source_index_evidence(
                    paths=fixture.paths,
                    expected_execution=runner.synthetic_source_index_execution_fixture(),
                    contract_file_sha256=runner.EXPECTED_CONTRACT_SHA256,
                    input_anchors={
                        "synthetic_fixture": dict(fixture.policy.source_reference)
                    },
                    policy=fixture.policy,
                )

        with TemporaryDirectory() as temporary:
            fixture = SyntheticFixture(Path(temporary))
            fixture.run()
            (fixture.paths.final_directory / "unexpected.txt").write_text("sentinel")
            with self.assertRaises(runner.SourceIndexRunnerError):
                runner.inspect_source_index_state(
                    paths=fixture.paths,
                    expected_execution=runner.synthetic_source_index_execution_fixture(),
                    contract_file_sha256=runner.EXPECTED_CONTRACT_SHA256,
                    input_anchors={
                        "synthetic_fixture": dict(fixture.policy.source_reference)
                    },
                    policy=fixture.policy,
                    require_production=False,
                )

    def test_marker_bool_int_alias_and_warning_absolute_path_reject(self) -> None:
        with TemporaryDirectory() as temporary:
            fixture = SyntheticFixture(Path(temporary))
            execution = runner.synthetic_source_index_execution_fixture()
            inputs = {"synthetic_fixture": dict(fixture.policy.source_reference)}
            marker = runner._marker_value(
                execution=execution,
                contract_file_sha256=runner.EXPECTED_CONTRACT_SHA256,
                input_anchors=inputs,
                policy=fixture.policy,
            )
            marker["attempt_number"] = True
            marker["semantic_sha256"] = runner.contract.semantic_sha256(marker)
            with self.assertRaises(runner.SourceIndexRunnerError):
                runner.validate_source_index_marker(
                    marker,
                    execution=execution,
                    contract_file_sha256=runner.EXPECTED_CONTRACT_SHA256,
                    input_anchors=inputs,
                    policy=fixture.policy,
                )
            warning = {
                "category_module": "builtins",
                "category_qualname": "RuntimeWarning",
                "message": "sentinel",
                "message_sha256": hashlib.sha256(b"sentinel").hexdigest(),
                "operation": runner.SourceIndexOperation.VERIFIED_BLOB_VALIDATION.value,
                "source_line": 1,
                "source_path": "/absolute/leak.py",
                "traceback_frames": [
                    {"function": "f", "line": 1, "source_path": "fixture.py"}
                ],
            }
            with self.assertRaises(runner.SourceIndexRunnerError):
                runner._validate_warning(warning)

    def test_rehashed_count_algebra_and_bool_alias_reject(self) -> None:
        with TemporaryDirectory() as temporary:
            fixture = SyntheticFixture(Path(temporary))
            fixture.run()
            report = json.loads(fixture.paths.final_report.read_text())
            execution = runner.synthetic_source_index_execution_fixture()
            inputs = {"synthetic_fixture": dict(fixture.policy.source_reference)}
            for mutation in ("environment_count", "bool_row_count"):
                with self.subTest(mutation=mutation):
                    forged = copy.deepcopy(report)
                    if mutation == "environment_count":
                        forged["outcome"]["counts"]["environment_counts"][
                            "SyntheticAlpha"
                        ] += 1
                    else:
                        forged["outcome"]["counts"]["row_count"] = True
                    forged["semantic_sha256"] = runner.contract.semantic_sha256(
                        forged
                    )
                    with self.assertRaises(runner.SourceIndexRunnerError):
                        runner.validate_source_index_report(
                            forged,
                            paths=fixture.paths,
                            expected_execution=execution,
                            contract_file_sha256=runner.EXPECTED_CONTRACT_SHA256,
                            input_anchors=inputs,
                            policy=fixture.policy,
                        )

    def test_competing_final_and_evidence_are_preserved(self) -> None:
        with TemporaryDirectory() as temporary:
            fixture = SyntheticFixture(Path(temporary))
            sentinel = b"competing-final\n"

            def compete_final() -> None:
                fixture.paths.final_directory.mkdir()
                (fixture.paths.final_directory / "sentinel").write_bytes(sentinel)

            with self.assertRaises(runner.SourceIndexRunnerError):
                fixture.run(before_publish=compete_final)
            self.assertEqual(
                (fixture.paths.final_directory / "sentinel").read_bytes(), sentinel
            )
            self.assertTrue(fixture.paths.attempt_marker.is_file())

        with TemporaryDirectory() as temporary:
            fixture = SyntheticFixture(Path(temporary))
            competing = b"competing-evidence\n"

            def compete_evidence() -> None:
                fixture.paths.tracked_evidence.write_bytes(competing)

            with self.assertRaises(runner.SourceIndexRunnerError):
                fixture.run(before_evidence_publish=compete_evidence)
            self.assertEqual(fixture.paths.tracked_evidence.read_bytes(), competing)
            self.assertEqual(len(runner._evidence_orphans(fixture.paths)), 1)

    def test_symlink_and_production_shaped_synthetic_policy_reject(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = SyntheticFixture(root)
            external = root / "external"
            external.mkdir()
            fixture.paths.bundle_parent.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(external, fixture.paths.bundle_parent)
            with self.assertRaises(runner.SourceIndexRunnerError):
                fixture.run()

        with TemporaryDirectory() as temporary:
            fixture = SyntheticFixture(Path(temporary))
            forged = replace(
                fixture.paths,
                source_snapshot=(
                    runner.PROJECT_ROOT / runner.contract.HTTP_SNAPSHOT_RELATIVE_PATH
                ),
            )
            with self.assertRaises(runner.SourceIndexRunnerError):
                runner.run_synthetic_source_index_transaction(
                    paths=forged,
                    policy=fixture.policy,
                    table_reader=lambda _path: self.fail(
                        "forged synthetic path reached production reader"
                    ),
                )

        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "synthetic.parquet"
            source.write_bytes(b"x")
            with self.assertRaises(runner.SourceIndexRunnerError):
                runner.SourceIndexPolicy.synthetic(
                    expected_rows=runner.contract.EXPECTED_ROW_COUNT,
                    expected_environments=("SyntheticOnly",),
                    expected_difficulty_counts={
                        "easy": 750,
                        "hard": 750,
                        "medium": 750,
                    },
                    category_environments={"synthetic": ("SyntheticOnly",)},
                    expected_blob_sha256="1" * 64,
                    expected_blob_size=1,
                )


if __name__ == "__main__":
    unittest.main()
