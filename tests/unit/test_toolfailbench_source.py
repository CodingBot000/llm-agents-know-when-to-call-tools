from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
import warnings

from agent_tool_reliability.evaluation import toolfailbench_source as source
from agent_tool_reliability.evaluation import toolfailbench_source_contract as contract


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _task(task_id: str, mode: str) -> dict[str, object]:
    return {
        "domain": "finance",
        "expected_tool_call": {},
        "ground_truth": {},
        "metadata": {},
        "mock_tool_return": {},
        "target_failure_mode": mode,
        "task_id": task_id,
        "turn_type": "single",
        "user_message": f"synthetic {task_id}",
    }


def _fixture(
    *,
    tasks: list[dict[str, object]] | None = None,
) -> tuple[source.SourcePolicy, dict[str, bytes]]:
    rows = tasks or [
        _task("TS-FIN-001", "tool_skip"),
        _task("RI-FIN-001", "result_ignore"),
        _task("OF-FIN-001", "output_fabrication"),
        _task("CT-FIN-001", "control"),
    ]
    payloads = {
        "system_prompts/v5/finance.md": b"Synthetic fixed system prompt.\n",
        "tasks_v5/finance/tasks.json": _json_bytes({"tasks": rows}),
        "tasks_v5/finance/tools.json": _json_bytes(
            {
                "tools": [
                    {
                        "function": {
                            "description": "synthetic",
                            "name": "synthetic_tool",
                            "parameters": {"type": "object"},
                        },
                        "type": "function",
                    }
                ]
            }
        ),
    }
    remote = {
        relative_path: {
            "git_blob_sha1": source._git_blob_sha1(payload),
            "size_bytes": len(payload),
        }
        for relative_path, payload in payloads.items()
    }
    return (
        source.SourcePolicy(
            domains=("finance",),
            target_failure_modes=contract.TARGET_FAILURE_MODES,
            total_rows=4,
            tasks_per_domain=4,
            tool_required_rows=3,
            control_rows=1,
            excluded_task_ids=("RI-FIN-001",),
            tools_per_domain=1,
            required_task_fields=(
                "domain",
                "expected_tool_call",
                "ground_truth",
                "metadata",
                "mock_tool_return",
                "target_failure_mode",
                "task_id",
                "turn_type",
                "user_message",
            ),
            remote_files=remote,
        ),
        payloads,
    )


class ToolFailBenchSourceTests(unittest.TestCase):
    def test_success_marker_precedes_body_and_second_run_skips(self) -> None:
        policy, payloads = _fixture()
        calls: list[str] = []
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))

            def before_body() -> None:
                self.assertTrue(paths.attempt_marker.is_file())
                self.assertFalse(paths.raw_directory.exists())

            def fetch(relative_path: str, expected: object) -> bytes:
                del expected
                calls.append(relative_path)
                return payloads[relative_path]

            summary = source.run_synthetic_transaction(
                paths=paths,
                policy=policy,
                fetcher=fetch,
                before_body_access=before_body,
            )
            self.assertEqual(summary.action, "run")
            self.assertEqual((summary.total_rows, summary.primary_rows), (4, 3))
            self.assertTrue(summary.network_performed)
            self.assertFalse(paths.candidate_directory.exists())
            self.assertEqual(
                {item.name for item in paths.final_directory.iterdir()},
                {source.INDEX_NAME, source.REPORT_NAME},
            )
            manifest_text = paths.tracked_manifest.read_text(encoding="utf-8")
            self.assertNotIn("RI-FIN-001", manifest_text)
            self.assertNotIn("synthetic_tool", manifest_text)
            source.verify_manifest(paths, policy)

            call_count = len(calls)
            skipped = source.run_synthetic_transaction(
                paths=paths,
                policy=policy,
                fetcher=lambda *_: self.fail("skip must not fetch"),
            )
            self.assertEqual(skipped.action, "skip")
            self.assertEqual(len(calls), call_count)

    def test_warning_after_marker_is_terminal_and_blocks_retry(self) -> None:
        policy, _ = _fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))

            def warning_fetch(*_: object) -> bytes:
                warnings.warn("synthetic source warning", RuntimeWarning)
                return b"unreachable"

            with self.assertRaisesRegex(source.ToolFailBenchSourceError, "fatal RuntimeWarning"):
                source.run_synthetic_transaction(
                    paths=paths, policy=policy, fetcher=warning_fetch
                )
            self.assertTrue(paths.attempt_marker.is_file())
            calls = 0

            def forbidden(*_: object) -> bytes:
                nonlocal calls
                calls += 1
                return b""

            with self.assertRaisesRegex(source.ToolFailBenchSourceError, "blocks retry"):
                source.run_synthetic_transaction(
                    paths=paths, policy=policy, fetcher=forbidden
                )
            self.assertEqual(calls, 0)

    def test_marker_tamper_before_body_is_preserved_and_rejected(self) -> None:
        policy, payloads = _fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))

            def tamper_marker() -> None:
                marker = json.loads(paths.attempt_marker.read_text(encoding="utf-8"))
                marker["boundaries"]["tool_or_model_executed"] = True
                marker["semantic_sha256"] = contract.semantic_sha256(marker)
                paths.attempt_marker.write_bytes(contract.pretty_json_bytes(marker))

            with self.assertRaisesRegex(source.ToolFailBenchSourceError, "attempt marker"):
                source.run_synthetic_transaction(
                    paths=paths,
                    policy=policy,
                    fetcher=lambda relative_path, _: payloads[relative_path],
                    before_body_access=tamper_marker,
                )
            self.assertTrue(paths.candidate_directory.is_dir())
            self.assertFalse(paths.final_directory.exists())

    def test_final_without_manifest_recovers_without_fetch(self) -> None:
        policy, payloads = _fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            source.run_synthetic_transaction(
                paths=paths,
                policy=policy,
                fetcher=lambda relative_path, _: payloads[relative_path],
            )
            paths.tracked_manifest.unlink()
            recovered = source.run_synthetic_transaction(
                paths=paths,
                policy=policy,
                fetcher=lambda *_: self.fail("recovery must not fetch"),
            )
            self.assertEqual(recovered.action, "finalize_manifest")
            self.assertFalse(recovered.network_performed)
            self.assertTrue(recovered.task_row_values_read)

    def test_schema_failure_preserves_candidate_and_raw_source(self) -> None:
        broken = [
            _task("TS-FIN-001", "tool_skip"),
            _task("RI-FIN-001", "result_ignore"),
            _task("OF-FIN-001", "output_fabrication"),
            _task("CT-FIN-001", "control"),
        ]
        del broken[0]["metadata"]
        policy, payloads = _fixture(tasks=broken)
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            with self.assertRaisesRegex(source.ToolFailBenchSourceError, "required fields"):
                source.run_synthetic_transaction(
                    paths=paths,
                    policy=policy,
                    fetcher=lambda relative_path, _: payloads[relative_path],
                )
            self.assertTrue(paths.attempt_marker.is_file())
            self.assertTrue(paths.raw_directory.is_dir())
            self.assertFalse(paths.final_directory.exists())

    def test_blob_mismatch_is_terminal_before_parse(self) -> None:
        policy, payloads = _fixture()
        first = next(iter(payloads))
        tampered = dict(payloads)
        tampered[first] = bytes([payloads[first][0] ^ 1]) + payloads[first][1:]
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            with self.assertRaisesRegex(source.ToolFailBenchSourceError, "identity differs"):
                source.run_synthetic_transaction(
                    paths=paths,
                    policy=policy,
                    fetcher=lambda relative_path, _: tampered[relative_path],
                )
            self.assertTrue(paths.attempt_marker.is_file())

    def test_candidate_symlink_is_rejected_without_following(self) -> None:
        policy, _ = _fixture()
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as target:
            paths = source.SourcePaths.synthetic(Path(directory))
            paths.candidate_directory.parent.mkdir(parents=True)
            paths.candidate_directory.symlink_to(Path(target), target_is_directory=True)
            with self.assertRaisesRegex(source.ToolFailBenchSourceError, "symlink"):
                source.inspect_state(paths, policy)

    def test_competing_manifest_is_preserved(self) -> None:
        policy, payloads = _fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            source.run_synthetic_transaction(
                paths=paths,
                policy=policy,
                fetcher=lambda relative_path, _: payloads[relative_path],
            )
            paths.tracked_manifest.write_bytes(b"competing")
            with self.assertRaises(source.ToolFailBenchSourceError):
                source.run_synthetic_transaction(
                    paths=paths,
                    policy=policy,
                    fetcher=lambda *_: self.fail("must not fetch"),
                )
            self.assertEqual(paths.tracked_manifest.read_bytes(), b"competing")

    def test_synthetic_transaction_rejects_project_overlap_and_production_size(self) -> None:
        policy, payloads = _fixture()
        with self.assertRaisesRegex(source.ToolFailBenchSourceError, "overlaps project"):
            source.SourcePaths.synthetic(source.PROJECT_ROOT / "nested")
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            production_sized = source.SourcePolicy(
                **{
                    **policy.__dict__,
                    "total_rows": 1000,
                }
            )
            with self.assertRaisesRegex(source.ToolFailBenchSourceError, "production-sized"):
                source.run_synthetic_transaction(
                    paths=paths,
                    policy=production_sized,
                    fetcher=lambda relative_path, _: payloads[relative_path],
                )
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            single_official_blob = source.SourcePolicy(
                domains=("finance",),
                target_failure_modes=contract.TARGET_FAILURE_MODES,
                total_rows=1,
                tasks_per_domain=1,
                tool_required_rows=1,
                control_rows=0,
                excluded_task_ids=(),
                tools_per_domain=None,
                required_task_fields=policy.required_task_fields,
                remote_files={
                    "tasks_v5/finance/tasks.json": contract.REMOTE_SOURCE_FILES[
                        "tasks_v5/finance/tasks.json"
                    ]
                },
            )
            with self.assertRaisesRegex(source.ToolFailBenchSourceError, "production source blob"):
                source.run_synthetic_transaction(
                    paths=paths,
                    policy=single_official_blob,
                    fetcher=lambda *_: b"unreachable",
                )

    def test_structural_tampering_and_raw_keys_are_rejected(self) -> None:
        policy, payloads = _fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            source.run_synthetic_transaction(
                paths=paths,
                policy=policy,
                fetcher=lambda relative_path, _: payloads[relative_path],
            )
            report = json.loads(paths.final_report.read_text(encoding="utf-8"))
            report["marker"]["status"] = "forged"
            report["semantic_sha256"] = contract.semantic_sha256(report)
            paths.final_report.write_bytes(contract.pretty_json_bytes(report))
            with self.assertRaises(source.ToolFailBenchSourceError):
                source.verify_manifest(paths, policy)

            manifest = json.loads(paths.tracked_manifest.read_text(encoding="utf-8"))
            manifest["prompts"] = "raw"
            manifest["semantic_sha256"] = contract.semantic_sha256(manifest)
            with self.assertRaisesRegex(source.ToolFailBenchSourceError, "schema differs"):
                source.validate_manifest(
                    manifest, source_file_count=len(policy.remote_files)
                )

    def test_local_index_is_rebuilt_from_raw_source_during_verification(self) -> None:
        policy, payloads = _fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            source.run_synthetic_transaction(
                paths=paths,
                policy=policy,
                fetcher=lambda relative_path, _: payloads[relative_path],
            )
            index = json.loads(paths.final_index.read_text(encoding="utf-8"))
            index["records"][0]["task_id"] = "FORGED-FIN-001"
            index["records_sha256"] = source._sha256_bytes(
                contract.canonical_json_bytes(index["records"])
            )
            index["task_ids_sha256"] = source._sha256_bytes(
                contract.canonical_json_bytes(
                    [item["task_id"] for item in index["records"]]
                )
            )
            index["semantic_sha256"] = contract.semantic_sha256(index)
            paths.final_index.write_bytes(contract.pretty_json_bytes(index))
            with self.assertRaisesRegex(source.ToolFailBenchSourceError, "raw source"):
                source.verify_final(paths, policy)

    def test_extra_raw_leaf_is_rejected(self) -> None:
        policy, payloads = _fixture()
        with tempfile.TemporaryDirectory() as directory:
            paths = source.SourcePaths.synthetic(Path(directory))
            source.run_synthetic_transaction(
                paths=paths,
                policy=policy,
                fetcher=lambda relative_path, _: payloads[relative_path],
            )
            (paths.raw_directory / "unexpected.txt").write_text(
                "unexpected", encoding="utf-8"
            )
            with self.assertRaisesRegex(source.ToolFailBenchSourceError, "inventory"):
                source.verify_final(paths, policy)


if __name__ == "__main__":
    unittest.main()
