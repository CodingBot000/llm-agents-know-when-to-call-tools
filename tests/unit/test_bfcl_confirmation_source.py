from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings

from agent_tool_reliability.evaluation import bfcl_confirmation_source as source
from agent_tool_reliability.evaluation import bfcl_confirmation_source_contract as contract


def _jsonl(rows: list[dict[str, object]]) -> bytes:
    return b"".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
        for row in rows
    )


def _rows(category: str, count: int) -> list[dict[str, object]]:
    return [
        {
            "function": [{"name": f"secret_{category}_{index}"}],
            "id": f"{category}_{index}",
            "question": [[{"content": f"secret query {category} {index}"}]],
        }
        for index in range(count)
    ]


def _fixture(
    *, reverse: bool = False,
    duplicate_id: bool = False,
) -> tuple[source.SourcePolicy, dict[str, bytes]]:
    category_rows = {
        "irrelevance": _rows("irrelevance", 3),
        "simple": _rows("simple", 3),
        "multiple": _rows("multiple", 3),
    }
    if reverse:
        category_rows = {key: list(reversed(value)) for key, value in category_rows.items()}
    if duplicate_id:
        category_rows["simple"][1]["id"] = "simple_0"
    payloads = {
        f"fixture_{category}.jsonl": _jsonl(rows)
        for category, rows in category_rows.items()
    }
    remote = {
        relative_path: {
            "category": relative_path.removeprefix("fixture_").removesuffix(".jsonl"),
            "expected_rows": 3,
            "git_blob_sha1": source._git_blob_sha1(payload),
            "routing_label": (
                "direct" if "irrelevance" in relative_path else "tool"
            ),
            "size_bytes": len(payload),
        }
        for relative_path, payload in payloads.items()
    }
    policy = source.SourcePolicy(
        category_order=("irrelevance", "simple", "multiple"),
        tool_positive_categories=("simple", "multiple"),
        direct_category="irrelevance",
        excluded_row_ids=("irrelevance_2",),
        positive_rows_per_category=1,
        expected_source_rows={
            "irrelevance": 3,
            "simple": 3,
            "multiple": 3,
        },
        expected_selected_direct_rows=2,
        expected_selected_tool_rows=2,
        expected_selected_rows=4,
        selection_namespace="synthetic-bfcl-selection-v1",
        source_revision="1" * 40,
        remote_files=remote,
    )
    return policy, payloads


def _fetch(payloads: dict[str, bytes]):
    return lambda relative_path, _: payloads[relative_path]


class BFCLConfirmationSourceTests(unittest.TestCase):
    def test_success_marker_precedes_body_selection_is_raw_free_and_skip_is_noop(self) -> None:
        policy, payloads = _fixture()
        calls: list[str] = []
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))

            def before_body() -> None:
                self.assertTrue(paths.attempt_marker.is_file())
                self.assertFalse(paths.raw_directory.exists())

            def fetch(relative_path: str, _: object) -> bytes:
                calls.append(relative_path)
                return payloads[relative_path]

            summary = source.run_synthetic_transaction(
                paths=paths,
                policy=policy,
                fetcher=fetch,
                before_body_access=before_body,
            )
            self.assertEqual(summary.action, "run")
            self.assertEqual(
                (summary.source_rows, summary.selected_rows), (9, 4)
            )
            self.assertEqual(
                (summary.selected_direct_rows, summary.selected_tool_rows), (2, 2)
            )
            self.assertFalse(paths.candidate_directory.exists())
            self.assertEqual(
                {item.name for item in paths.final_directory.iterdir()},
                {source.INDEX_NAME, source.REPORT_NAME},
            )
            manifest_text = paths.tracked_manifest.read_text(encoding="utf-8")
            self.assertNotIn("irrelevance_2", manifest_text)
            self.assertNotIn("secret query", manifest_text)
            self.assertNotIn("secret_simple", manifest_text)
            source.verify_manifest(paths, policy)

            count = len(calls)
            skipped = source.run_synthetic_transaction(
                paths=paths,
                policy=policy,
                fetcher=lambda *_: self.fail("skip must not fetch"),
            )
            self.assertEqual(skipped.action, "skip")
            self.assertFalse(skipped.network_performed)
            self.assertEqual(len(calls), count)

    def test_selection_is_id_hash_stable_after_source_order_reversal(self) -> None:
        selected: list[list[str]] = []
        for reverse in (False, True):
            policy, payloads = _fixture(reverse=reverse)
            with tempfile.TemporaryDirectory() as directory:
                paths = source.SourcePaths.synthetic(Path(directory))
                source.run_synthetic_transaction(
                    paths=paths, policy=policy, fetcher=_fetch(payloads)
                )
                index = json.loads(paths.final_index.read_text(encoding="utf-8"))
                selected.append([record["row_id"] for record in index["records"]])
        self.assertEqual(selected[0], selected[1])
        self.assertNotIn("irrelevance_2", selected[0])

    def test_warning_after_marker_is_terminal_and_retry_never_fetches(self) -> None:
        policy, _ = _fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))

            def warning_fetch(*_: object) -> bytes:
                warnings.warn("synthetic warning", RuntimeWarning)
                return b"unreachable"

            with self.assertRaisesRegex(source.BFCLConfirmationSourceError, "fatal RuntimeWarning"):
                source.run_synthetic_transaction(
                    paths=paths, policy=policy, fetcher=warning_fetch
                )
            self.assertTrue(paths.attempt_marker.is_file())
            calls = 0

            def forbidden(*_: object) -> bytes:
                nonlocal calls
                calls += 1
                return b""

            with self.assertRaisesRegex(source.BFCLConfirmationSourceError, "blocks retry"):
                source.run_synthetic_transaction(
                    paths=paths, policy=policy, fetcher=forbidden
                )
            self.assertEqual(calls, 0)

    def test_crash_after_marker_preserves_candidate_and_blocks_retry(self) -> None:
        policy, payloads = _fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            with self.assertRaisesRegex(RuntimeError, "synthetic crash"):
                source.run_synthetic_transaction(
                    paths=paths,
                    policy=policy,
                    fetcher=_fetch(payloads),
                    before_body_access=lambda: (_ for _ in ()).throw(
                        RuntimeError("synthetic crash")
                    ),
                )
            self.assertTrue(paths.attempt_marker.is_file())
            with self.assertRaisesRegex(source.BFCLConfirmationSourceError, "blocks retry"):
                source.run_synthetic_transaction(
                    paths=paths,
                    policy=policy,
                    fetcher=lambda *_: self.fail("must not fetch"),
                )

    def test_marker_tamper_is_rejected_before_fetch_and_preserved(self) -> None:
        policy, payloads = _fixture()
        calls = 0
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))

            def tamper() -> None:
                marker = json.loads(paths.attempt_marker.read_text(encoding="utf-8"))
                marker["boundaries"]["remote_body_read_before_marker"] = True
                marker["semantic_sha256"] = contract.semantic_sha256(marker)
                paths.attempt_marker.write_bytes(contract.pretty_json_bytes(marker))

            def forbidden(relative_path: str, _: object) -> bytes:
                nonlocal calls
                calls += 1
                return payloads[relative_path]

            with self.assertRaisesRegex(source.BFCLConfirmationSourceError, "marker differs"):
                source.run_synthetic_transaction(
                    paths=paths,
                    policy=policy,
                    fetcher=forbidden,
                    before_body_access=tamper,
                )
            self.assertEqual(calls, 0)
            self.assertTrue(paths.attempt_marker.is_file())

    def test_blob_mismatch_is_terminal_before_json_parse(self) -> None:
        policy, payloads = _fixture()
        first = next(iter(payloads))
        tampered = dict(payloads)
        tampered[first] = bytes([payloads[first][0] ^ 1]) + payloads[first][1:]
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            with self.assertRaisesRegex(source.BFCLConfirmationSourceError, "identity differs"):
                source.run_synthetic_transaction(
                    paths=paths, policy=policy, fetcher=_fetch(tampered)
                )
            self.assertTrue(paths.attempt_marker.is_file())
            self.assertFalse(paths.candidate_index.exists())

    def test_duplicate_id_schema_failure_preserves_raw_and_candidate(self) -> None:
        policy, payloads = _fixture(duplicate_id=True)
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            with self.assertRaisesRegex(source.BFCLConfirmationSourceError, "not unique"):
                source.run_synthetic_transaction(
                    paths=paths, policy=policy, fetcher=_fetch(payloads)
                )
            self.assertTrue(paths.attempt_marker.is_file())
            self.assertTrue(paths.raw_directory.is_dir())
            self.assertFalse(paths.final_directory.exists())

    def test_final_without_manifest_recovers_without_network(self) -> None:
        policy, payloads = _fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            source.run_synthetic_transaction(
                paths=paths, policy=policy, fetcher=_fetch(payloads)
            )
            paths.tracked_manifest.unlink()
            recovered = source.run_synthetic_transaction(
                paths=paths,
                policy=policy,
                fetcher=lambda *_: self.fail("manifest recovery must not fetch"),
            )
            self.assertEqual(recovered.action, "finalize_manifest")
            self.assertFalse(recovered.network_performed)
            self.assertFalse(recovered.task_row_values_read)

    def test_light_state_inspection_does_not_read_or_parse_source_rows(self) -> None:
        policy, payloads = _fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            source.run_synthetic_transaction(
                paths=paths, policy=policy, fetcher=_fetch(payloads)
            )
            first = next(iter(policy.remote_files))
            paths.raw_file(first).write_bytes(b"not-json-and-not-the-fixed-blob")
            decision = source.inspect_state(
                paths, policy, verify_artifacts=False
            )
            self.assertEqual(decision.action, "skip")
            with self.assertRaisesRegex(source.BFCLConfirmationSourceError, "blob differs"):
                source.inspect_state(paths, policy, verify_artifacts=True)

    def test_candidate_symlink_and_manifest_orphan_are_rejected(self) -> None:
        policy, _ = _fixture()
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as target:
            paths = source.SourcePaths.synthetic(Path(directory))
            paths.candidate_directory.parent.mkdir(parents=True)
            paths.candidate_directory.symlink_to(Path(target), target_is_directory=True)
            with self.assertRaisesRegex(source.BFCLConfirmationSourceError, "symlink"):
                source.inspect_state(paths, policy)
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            paths.tracked_manifest.parent.mkdir(parents=True, exist_ok=True)
            orphan = paths.tracked_manifest.with_name(
                f".{paths.tracked_manifest.name}.crash.candidate"
            )
            orphan.write_bytes(b"orphan")
            with self.assertRaisesRegex(source.BFCLConfirmationSourceError, "orphan"):
                source.inspect_state(paths, policy)
            self.assertEqual(orphan.read_bytes(), b"orphan")

    def test_competing_manifest_and_final_directory_are_preserved(self) -> None:
        policy, payloads = _fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            source.run_synthetic_transaction(
                paths=paths, policy=policy, fetcher=_fetch(payloads)
            )
            paths.tracked_manifest.write_bytes(b"competing")
            with self.assertRaises(source.BFCLConfirmationSourceError):
                source.run_synthetic_transaction(
                    paths=paths,
                    policy=policy,
                    fetcher=lambda *_: self.fail("must not fetch"),
                )
            self.assertEqual(paths.tracked_manifest.read_bytes(), b"competing")
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))

            def create_competitor() -> None:
                paths.final_directory.mkdir(parents=True)
                (paths.final_directory / "competing").write_bytes(b"preserve")

            with self.assertRaisesRegex(source.BFCLConfirmationSourceError, "competing final"):
                source.run_synthetic_transaction(
                    paths=paths,
                    policy=policy,
                    fetcher=_fetch(payloads),
                    before_body_access=create_competitor,
                )
            self.assertEqual(
                (paths.final_directory / "competing").read_bytes(), b"preserve"
            )
            self.assertTrue(paths.candidate_directory.is_dir())

    def test_synthetic_cannot_overlap_project_or_use_production_source(self) -> None:
        policy, payloads = _fixture()
        with self.assertRaisesRegex(source.BFCLConfirmationSourceError, "overlaps project"):
            source.SourcePaths.synthetic(source.PROJECT_ROOT / "nested")
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            changed = deepcopy(policy)
            changed = source.SourcePolicy(
                **{
                    **changed.__dict__,
                    "remote_files": {
                        "BFCL_v3_simple.json": next(iter(policy.remote_files.values()))
                    },
                    "expected_source_rows": {"irrelevance": 3, "simple": 3, "multiple": 3},
                }
            )
            with self.assertRaisesRegex(source.BFCLConfirmationSourceError, "production source path"):
                source.run_synthetic_transaction(
                    paths=paths, policy=changed, fetcher=_fetch(payloads)
                )

    def test_rehashed_raw_key_and_aggregate_tamper_are_rejected(self) -> None:
        policy, payloads = _fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            source.run_synthetic_transaction(
                paths=paths, policy=policy, fetcher=_fetch(payloads)
            )
            manifest = json.loads(paths.tracked_manifest.read_text(encoding="utf-8"))
            manifest["question"] = "RAW SECRET"
            manifest["semantic_sha256"] = contract.semantic_sha256(manifest)
            with self.assertRaisesRegex(source.BFCLConfirmationSourceError, "schema"):
                source.validate_manifest(manifest, source_file_count=3)

            index = json.loads(paths.final_index.read_text(encoding="utf-8"))
            index["aggregates"]["selected_rows"] += 1
            index["semantic_sha256"] = contract.semantic_sha256(index)
            with self.assertRaisesRegex(source.BFCLConfirmationSourceError, "aggregates"):
                source.validate_index(index, policy=policy)

            report = json.loads(paths.final_report.read_text(encoding="utf-8"))
            report["execution"]["worktree_clean_before_attempt"] = 1
            report["semantic_sha256"] = contract.semantic_sha256(report)
            with self.assertRaisesRegex(source.BFCLConfirmationSourceError, "execution"):
                source.validate_report(report, policy=policy)

            clean_manifest = json.loads(
                paths.tracked_manifest.read_text(encoding="utf-8")
            )
            clean_manifest["terminal_report"]["size_bytes"] = True
            clean_manifest["semantic_sha256"] = contract.semantic_sha256(clean_manifest)
            with self.assertRaisesRegex(source.BFCLConfirmationSourceError, "reference"):
                source.validate_manifest(clean_manifest, source_file_count=3)

    def test_production_verifier_reports_local_row_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            paths.tracked_manifest.parent.mkdir(parents=True, exist_ok=True)
            paths.tracked_manifest.write_bytes(b"{}")
            manifest = {
                "aggregates": {
                    "selected_direct_rows": 239,
                    "selected_rows": 479,
                    "selected_tool_rows": 240,
                    "source_rows": 1240,
                },
                "execution": {},
                "semantic_sha256": "a" * 64,
            }
            with (
                patch.object(source, "_require_clean"),
                patch.object(source.SourcePaths, "production", return_value=paths),
                patch.object(source, "verify_manifest", return_value=manifest),
                patch.object(source, "_validate_stored_execution"),
            ):
                summary = source.verify_production_artifacts()
            self.assertEqual(summary.action, "verified")
            self.assertFalse(summary.network_performed)
            self.assertTrue(summary.source_bytes_read)
            self.assertTrue(summary.task_row_values_read)

    def test_stored_execution_is_bound_to_historical_git_commit(self) -> None:
        path = source.PROJECT_ROOT / contract.TRACKED_MANIFEST_RELATIVE_PATH
        manifest = json.loads(path.read_text(encoding="utf-8"))
        execution = manifest["execution"]
        source._validate_stored_execution(execution)

        forged = deepcopy(execution)
        relative_path = source.IMPLEMENTATION_RELATIVE_PATHS[0]
        forged["execution_files"][relative_path]["file_sha256"] = "f" * 64
        forged["execution_files_sha256"] = source._sha256_bytes(
            source._canonical(forged["execution_files"])
        )
        with self.assertRaisesRegex(
            source.BFCLConfirmationSourceError, "differs from its Git commit"
        ):
            source._validate_stored_execution(forged)


if __name__ == "__main__":
    unittest.main()
