from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from agent_tool_reliability.agent import agent_trace_integration_smoke as smoke


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/run_agent_trace_integration_smoke.py"


def context() -> smoke.ExecutionContext:
    return smoke.ExecutionContext(
        commit="a" * 40,
        tree="b" * 40,
        files={relative: "c" * 64 for relative in smoke.EXECUTION_RELATIVE_PATHS},
    )


def walk_keys(value: object) -> set[str]:
    result: set[str] = set()
    if type(value) is dict:
        result.update(value)
        for child in value.values():
            result.update(walk_keys(child))
    elif type(value) is list:
        for child in value:
            result.update(walk_keys(child))
    return result


class AgentTraceIntegrationSmokeWorkflowTests(unittest.TestCase):
    def test_bounded_add_is_pure_bounded_and_controlled(self) -> None:
        self.assertEqual(smoke.bounded_add(2, 3), {"status": "ok", "value": 5})
        self.assertEqual(
            smoke.bounded_add(2, 3, fail=True),
            {"code": "synthetic_failure", "status": "error"},
        )
        with self.assertRaises(smoke.AgentTraceIntegrationSmokeError):
            smoke.bounded_add(1_000_001, 0)

    def test_trace_ids_are_contract_derived_and_role_bounded(self) -> None:
        semantic = "d" * 64
        values = [smoke.trace_id_for_role(role, semantic) for role in smoke.contract.CASE_ROLES]
        self.assertEqual(len(set(values)), 3)
        self.assertTrue(all(len(item) == 32 for item in values))
        with self.assertRaises(smoke.AgentTraceIntegrationSmokeError):
            smoke.trace_id_for_role("unknown", semantic)

    def test_graph_executes_exact_three_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = smoke.SmokePaths.synthetic(Path(directory))
            ticks = iter((10_000_000, 12_000_000, 20_000_000, 23_000_000))
            graph = smoke.build_graph(paths, clock=lambda: next(ticks))
            semantic = smoke.contract.verify()["semantic_sha256"]
            records = [
                smoke._case_record(graph.invoke(smoke.initial_state(role, semantic)))
                for role in smoke.contract.CASE_ROLES
            ]
            self.assertEqual(
                [item["path"] for item in records],
                [list(smoke.EXPECTED_PATHS[role]) for role in smoke.contract.CASE_ROLES],
            )
            self.assertEqual(
                [item["final_status"] for item in records],
                ["success", "success", "abstained"],
            )
            self.assertEqual([item["tool_latency_ms"] for item in records], [None, 2.0, 3.0])

    def test_synthetic_token_units_are_explicit(self) -> None:
        value = smoke.initial_state("direct_success", "e" * 64)
        self.assertEqual(value["input_tokens"], len(value["query"].split()))
        self.assertEqual(value["output_tokens"], 0)

    def test_full_transaction_and_strict_replay(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = smoke.SmokePaths.synthetic(Path(directory))
            result = smoke.run_once(paths, context=context())
            self.assertEqual(result["aggregate"]["case_count"], 3)
            self.assertEqual(result["aggregate"]["tool_count"], 2)
            self.assertEqual(result["aggregate"]["success_count"], 2)
            self.assertEqual(result["aggregate"]["abstained_count"], 1)
            self.assertEqual(smoke.verify_result(paths, strict_replay=True), result)
            self.assertEqual(stat.S_IMODE(paths.attempt.parent.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(paths.attempt.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(paths.result.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(paths.evidence.stat().st_mode), 0o644)
            self.assertEqual(stat.S_IMODE(paths.trace_root.stat().st_mode), 0o700)

    def test_evidence_is_raw_free(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = smoke.SmokePaths.synthetic(Path(directory))
            smoke.run_once(paths, context=context())
            evidence = json.loads(paths.evidence.read_text(encoding="utf-8"))
            self.assertFalse(
                walk_keys(evidence) & {"query", "task_id", "trace_id", "tool_result"}
            )
            self.assertNotIn("tool_latency_ms", walk_keys(evidence))

    def test_marker_precedes_workflow_and_failure_blocks_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = smoke.SmokePaths.synthetic(Path(directory))

            def crash(*_args: object, **_kwargs: object) -> object:
                self.assertTrue(paths.attempt.is_file())
                raise RuntimeError("synthetic crash")

            with mock.patch.object(smoke, "execute_cases", side_effect=crash):
                with self.assertRaises(RuntimeError):
                    smoke.run_once(paths, context=context())
            self.assertEqual(smoke.inspect_state(paths), "terminal-incomplete")
            with self.assertRaisesRegex(smoke.AgentTraceIntegrationSmokeError, "cannot be retried"):
                smoke.run_once(paths, context=context())

    def test_complete_transaction_is_no_clobber_and_verify_is_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = smoke.SmokePaths.synthetic(Path(directory))
            expected = smoke.run_once(paths, context=context())
            tracked = (paths.attempt, paths.result, paths.evidence)
            before = {p: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in tracked}
            self.assertEqual(smoke.verify_result(paths, strict_replay=False), expected)
            with self.assertRaises(smoke.AgentTraceIntegrationSmokeError):
                smoke.run_once(paths, context=context())
            after = {p: (p.stat().st_ino, p.stat().st_mtime_ns, p.read_bytes()) for p in tracked}
            self.assertEqual(after, before)

    def test_trace_tamper_is_sanitized_and_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            paths = smoke.SmokePaths.synthetic(Path(directory))
            result = smoke.run_once(paths, context=context())
            trace_id = result["cases"][0]["trace_id"]
            path = paths.trace_root / f"{trace_id}.json"
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(
                smoke.AgentTraceIntegrationSmokeError, "stored trace invalid"
            ):
                smoke.verify_result(paths, strict_replay=False)

    def test_synthetic_root_cannot_overlap_project(self) -> None:
        paths = smoke.SmokePaths.synthetic(PROJECT_ROOT / "synthetic-overlap")
        with self.assertRaisesRegex(smoke.AgentTraceIntegrationSmokeError, "inside project"):
            smoke._assert_paths(paths)

    def test_preregistration_commit_has_no_runner_blobs(self) -> None:
        if not (PROJECT_ROOT / ".git").exists():
            return
        for relative in smoke.EXECUTION_RELATIVE_PATHS:
            result = subprocess.run(
                ["git", "cat-file", "-e", f"{smoke.PREREGISTRATION_COMMIT}:{relative}"],
                cwd=PROJECT_ROOT,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)

    def test_verify_input_is_read_only_and_reports_current_state(self) -> None:
        paths = smoke.SmokePaths.production_paths()
        before = smoke.inspect_state(paths)
        value = smoke.verify_input()
        self.assertEqual(value["production_state"], before)
        self.assertFalse(value["integration_or_tool_performed"])
        self.assertEqual(smoke.inspect_state(paths), before)

    def test_cli_gates_precede_runtime_import(self) -> None:
        for arguments in (
            ("verify-input",),
            ("run", "--offline"),
            ("verify", "--offline", "--confirm-integration-smoke"),
        ):
            result = subprocess.run(
                [sys.executable, str(SCRIPT), *arguments],
                cwd=PROJECT_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)

    def test_cli_verify_input_emits_no_sensitive_value(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "verify-input", "--offline"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
            env={**dict(os.environ), "PYTHONPATH": str(PROJECT_ROOT / "src")},
        )
        summary = json.loads(result.stdout)
        self.assertEqual(summary["action"], "verified-input")
        self.assertEqual(
            summary["production_state"],
            smoke.inspect_state(smoke.SmokePaths.production_paths()),
        )
        self.assertFalse(summary["trace_persisted"])
        self.assertFalse(summary["raw_or_sensitive_value_emitted"])


if __name__ == "__main__":
    unittest.main()
