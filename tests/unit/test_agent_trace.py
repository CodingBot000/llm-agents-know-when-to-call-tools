from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest import mock

from agent_tool_reliability.observability import agent_trace


def direct_trace() -> dict[str, object]:
    return {
        "schema_version": 1,
        "trace_id": "a" * 32,
        "task_id": "synthetic-task-1",
        "query": "What is 2 + 2?",
        "probe_probability": 0.1,
        "route": "direct",
        "tool": None,
        "tool_latency_ms": None,
        "tool_result": None,
        "verifier": "not_run",
        "retry_count": 0,
        "final_status": "success",
        "tokens": 12,
    }


def tool_trace() -> dict[str, object]:
    value = direct_trace()
    value.update(
        {
            "trace_id": "b" * 32,
            "probe_probability": 0.9,
            "route": "tool",
            "tool": "calculator",
            "tool_latency_ms": 1.25,
            "tool_result": {"nested": [{"answer": 4}], "ok": True},
            "verifier": "passed",
            "tokens": 18,
        }
    )
    return value


class AgentTraceValidationTests(unittest.TestCase):
    def test_direct_and_tool_examples_validate_without_mutation(self) -> None:
        for value in (direct_trace(), tool_trace()):
            original = deepcopy(value)
            self.assertEqual(agent_trace.validate_trace(value), value)
            self.assertEqual(value, original)

    def test_exact_field_set_schema_and_trace_id_are_required(self) -> None:
        for mutation in ("missing", "extra"):
            value = direct_trace()
            if mutation == "missing":
                value.pop("tokens")
            else:
                value["extra"] = 1
            with self.subTest(mutation=mutation), self.assertRaisesRegex(
                agent_trace.AgentTraceError, "field set differs"
            ):
                agent_trace.validate_trace(value)
        for bad in (True, 1.0, 2):
            value = direct_trace()
            value["schema_version"] = bad
            with self.subTest(schema=bad), self.assertRaisesRegex(
                agent_trace.AgentTraceError, "schema_version"
            ):
                agent_trace.validate_trace(value)
        for bad in ("A" * 32, "a" * 31, "g" * 32, 1):
            value = direct_trace()
            value["trace_id"] = bad
            with self.subTest(trace_id=bad), self.assertRaisesRegex(
                agent_trace.AgentTraceError, "trace_id"
            ):
                agent_trace.validate_trace(value)

    def test_numeric_types_ranges_and_nonfinite_values_fail_closed(self) -> None:
        cases = (
            ("probe_probability", True),
            ("probe_probability", -0.01),
            ("probe_probability", 1.01),
            ("probe_probability", math.nan),
            ("tool_latency_ms", True),
            ("retry_count", True),
            ("retry_count", -1),
            ("tokens", 1.0),
        )
        for field, bad in cases:
            value = tool_trace() if field == "tool_latency_ms" else direct_trace()
            value[field] = bad
            with self.subTest(field=field, bad=bad), self.assertRaises(
                agent_trace.AgentTraceError
            ):
                agent_trace.validate_trace(value)

    def test_utf8_byte_limits_not_character_counts_are_enforced(self) -> None:
        value = direct_trace()
        value["query"] = "가" * 21_846
        with self.assertRaisesRegex(agent_trace.AgentTraceError, "UTF-8 byte limit"):
            agent_trace.validate_trace(value)
        value = direct_trace()
        value["task_id"] = "가" * 342
        with self.assertRaisesRegex(agent_trace.AgentTraceError, "UTF-8 byte limit"):
            agent_trace.validate_trace(value)

    def test_route_and_final_status_relations_are_enforced(self) -> None:
        value = direct_trace()
        value["tool"] = "calculator"
        with self.assertRaisesRegex(agent_trace.AgentTraceError, "direct route"):
            agent_trace.validate_trace(value)

        for missing in ("tool", "tool_latency_ms", "tool_result"):
            value = tool_trace()
            value[missing] = None
            with self.subTest(missing=missing), self.assertRaisesRegex(
                agent_trace.AgentTraceError, "tool route requires"
            ):
                agent_trace.validate_trace(value)
        value = tool_trace()
        value["tool"] = ""
        with self.assertRaisesRegex(agent_trace.AgentTraceError, "nonempty tool"):
            agent_trace.validate_trace(value)

        value = direct_trace()
        value["verifier"] = "failed"
        with self.assertRaisesRegex(agent_trace.AgentTraceError, "success requires"):
            agent_trace.validate_trace(value)
        value = direct_trace()
        value["final_status"] = "failed"
        value["verifier"] = "passed"
        with self.assertRaisesRegex(agent_trace.AgentTraceError, "cannot have passed"):
            agent_trace.validate_trace(value)

    def test_unknown_enums_are_rejected(self) -> None:
        for field, bad in (
            ("route", "fallback"),
            ("verifier", "unknown"),
            ("final_status", "done"),
        ):
            value = direct_trace()
            value[field] = bad
            with self.subTest(field=field), self.assertRaises(
                agent_trace.AgentTraceError
            ):
                agent_trace.validate_trace(value)

    def test_nested_credential_keys_are_case_insensitive_and_suffix_aware(self) -> None:
        for key in ("authorization", "Authorization", "user_api_key", "x_session_token"):
            value = tool_trace()
            value["tool_result"] = {"safe": [{key: "must-not-be-echoed"}]}
            with self.subTest(key=key), self.assertRaisesRegex(
                agent_trace.AgentTraceError, "forbidden credential-like key"
            ):
                agent_trace.validate_trace(value)
        value = tool_trace()
        value["tool_result"] = {"authorization_status": "absent", "monkey": "ok"}
        self.assertEqual(agent_trace.validate_trace(value), value)

    def test_tool_result_must_be_strict_json_object_with_finite_numbers(self) -> None:
        for bad in ([1, 2], {"values": (1, 2)}, {"value": math.inf}, {1: "bad"}):
            value = tool_trace()
            value["tool_result"] = bad
            with self.subTest(bad=bad), self.assertRaises(agent_trace.AgentTraceError):
                agent_trace.validate_trace(value)

    def test_tool_result_and_whole_file_byte_limits_are_enforced(self) -> None:
        value = tool_trace()
        value["tool_result"] = {"value": "x" * agent_trace.MAX_TOOL_RESULT_CANONICAL_BYTES}
        with self.assertRaisesRegex(agent_trace.AgentTraceError, "canonical JSON byte"):
            agent_trace.validate_trace(value)

    def test_strict_loader_rejects_duplicates_constants_trailing_and_nonobjects(self) -> None:
        text = json.dumps(direct_trace())
        duplicate = text.replace(
            '"task_id": "synthetic-task-1"',
            '"task_id": "synthetic-task-1", "task_id": "other"',
            1,
        )
        payloads = (
            duplicate.encode(),
            text.replace("0.1", "NaN", 1).encode(),
            (text + " trailing").encode(),
            b"[]",
            b"\xff",
        )
        for payload in payloads:
            with self.subTest(payload=payload[:20]), self.assertRaises(
                agent_trace.AgentTraceError
            ):
                agent_trace.load_trace_bytes(payload)

    def test_loader_accepts_noncanonical_whitespace_but_writer_is_deterministic(self) -> None:
        payload = json.dumps(direct_trace(), separators=(",", ":")).encode()
        value = agent_trace.load_trace_bytes(payload)
        self.assertEqual(value, direct_trace())
        self.assertTrue(agent_trace.trace_json_bytes(value).endswith(b"\n"))
        self.assertEqual(len(agent_trace.trace_file_sha256(value)), 64)

    def test_validation_imports_no_numeric_or_agent_runtime(self) -> None:
        roots = {"numpy", "torch", "sklearn", "safetensors", "langgraph"}
        before = {name for name in sys.modules if name.split(".")[0] in roots}
        agent_trace.validate_trace(direct_trace())
        after = {name for name in sys.modules if name.split(".")[0] in roots}
        self.assertEqual(after, before)

    def test_preregistration_identity_and_fixed_local_root_are_explicit(self) -> None:
        self.assertEqual(
            agent_trace.PREREGISTRATION_COMMIT,
            "d37e0b2f06857ffbee3af3b30b1c55dbed2107d6",
        )
        self.assertEqual(
            agent_trace.LOCAL_TRACE_ROOT,
            agent_trace.PROJECT_ROOT / "experiments/local/phase13/agent_traces_v1",
        )


class AgentTracePersistenceTests(unittest.TestCase):
    def test_synthetic_round_trip_is_private_pretty_and_candidate_free(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "traces"
            value = tool_trace()
            final = agent_trace.store_trace(value, root=root)
            self.assertEqual(final, root / f"{value['trace_id']}.json")
            self.assertEqual(final.read_bytes(), agent_trace.trace_json_bytes(value))
            self.assertEqual(stat.S_IMODE(final.stat().st_mode), 0o600)
            self.assertFalse((root / f".{value['trace_id']}.json.candidate").exists())
            self.assertEqual(agent_trace.inspect_trace_state(value["trace_id"], root=root), "final")
            before = final.stat()
            self.assertEqual(agent_trace.verify_stored_trace(value["trace_id"], root=root), value)
            after = final.stat()
            self.assertEqual(
                (after.st_ino, after.st_mtime_ns, after.st_size),
                (before.st_ino, before.st_mtime_ns, before.st_size),
            )

    def test_existing_final_is_never_overwritten_even_when_bytes_match(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "traces"
            value = direct_trace()
            final = agent_trace.store_trace(value, root=root)
            original = final.read_bytes()
            with self.assertRaisesRegex(agent_trace.AgentTraceError, "no-clobber"):
                agent_trace.store_trace(value, root=root)
            self.assertEqual(final.read_bytes(), original)

    def test_stale_candidate_blocks_same_trace_id(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "traces"
            root.mkdir(mode=0o700)
            value = direct_trace()
            candidate = root / f".{value['trace_id']}.json.candidate"
            candidate.write_bytes(b"partial")
            candidate.chmod(0o600)
            with self.assertRaisesRegex(agent_trace.AgentTraceError, "candidate"):
                agent_trace.store_trace(value, root=root)
            self.assertEqual(candidate.read_bytes(), b"partial")

    def test_publish_failure_preserves_candidate_and_blocks_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "traces"
            value = direct_trace()
            with mock.patch.object(agent_trace.os, "link", side_effect=OSError("synthetic")):
                with self.assertRaisesRegex(OSError, "synthetic"):
                    agent_trace.store_trace(value, root=root)
            paths = agent_trace.trace_paths(value["trace_id"], root=root)
            self.assertTrue(paths.candidate.is_file())
            self.assertFalse(paths.final.exists())
            self.assertEqual(agent_trace.inspect_trace_state(value["trace_id"], root=root), "candidate")
            with self.assertRaisesRegex(agent_trace.AgentTraceError, "candidate"):
                agent_trace.store_trace(value, root=root)

    def test_candidate_and_final_conflict_blocks_verify(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "traces"
            value = direct_trace()
            final = agent_trace.store_trace(value, root=root)
            candidate = root / f".{value['trace_id']}.json.candidate"
            candidate.write_bytes(final.read_bytes())
            candidate.chmod(0o600)
            with self.assertRaisesRegex(agent_trace.AgentTraceError, "candidate-and-final"):
                agent_trace.verify_stored_trace(value["trace_id"], root=root)

    def test_corruption_permissions_symlink_and_filename_mismatch_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)

            corrupt_root = base / "corrupt"
            value = direct_trace()
            final = agent_trace.store_trace(value, root=corrupt_root)
            final.write_bytes(b"{}\n")
            final.chmod(0o600)
            with self.assertRaises(agent_trace.AgentTraceError):
                agent_trace.verify_stored_trace(value["trace_id"], root=corrupt_root)

            permission_root = base / "permission"
            final = agent_trace.store_trace(value, root=permission_root)
            final.chmod(0o644)
            with self.assertRaisesRegex(agent_trace.AgentTraceError, "permissions"):
                agent_trace.verify_stored_trace(value["trace_id"], root=permission_root)

            symlink_root = base / "symlink"
            symlink_root.mkdir(mode=0o700)
            target = base / "target.json"
            target.write_bytes(agent_trace.trace_json_bytes(value))
            target.chmod(0o600)
            (symlink_root / f"{value['trace_id']}.json").symlink_to(target)
            with self.assertRaisesRegex(agent_trace.AgentTraceError, "symlink"):
                agent_trace.verify_stored_trace(value["trace_id"], root=symlink_root)

            mismatch_root = base / "mismatch"
            final = agent_trace.store_trace(value, root=mismatch_root)
            other_id = "c" * 32
            final.rename(mismatch_root / f"{other_id}.json")
            with self.assertRaisesRegex(agent_trace.AgentTraceError, "filename and trace_id"):
                agent_trace.verify_stored_trace(other_id, root=mismatch_root)

    def test_arbitrary_repository_root_is_rejected_without_creation(self) -> None:
        bad = agent_trace.PROJECT_ROOT / "agent-trace-forbidden-test-root"
        self.assertFalse(bad.exists())
        with self.assertRaisesRegex(agent_trace.AgentTraceError, "fixed local root"):
            agent_trace.store_trace(direct_trace(), root=bad)
        self.assertFalse(bad.exists())

    def test_trace_root_directory_must_hide_sensitive_filenames(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "traces"
            root.mkdir(mode=0o755)
            root.chmod(0o755)
            with self.assertRaisesRegex(agent_trace.AgentTraceError, "permissions"):
                agent_trace.store_trace(direct_trace(), root=root)
            self.assertEqual(list(root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
