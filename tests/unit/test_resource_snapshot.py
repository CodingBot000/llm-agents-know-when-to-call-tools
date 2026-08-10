from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
import os
import unittest

from agent_tool_reliability.observability.resource_snapshot import (
    ResourceObservationError,
    capture_process_snapshot,
    current_process_peak_rss_bytes,
    explain_memory_accounting,
    parse_ps_memory,
    physical_memory_bytes,
    sample_process,
    validate_snapshot,
)


class ResourceSnapshotTests(unittest.TestCase):
    def test_ps_units_are_converted_and_bad_rows_fail_closed(self) -> None:
        self.assertEqual(parse_ps_memory("1024 131072\n"), (1_048_576, 134_217_728))
        for value in ("", "1", "1 2 3", "x 2", "0 2", "1 2\n3 4\n"):
            with self.subTest(value=value):
                with self.assertRaises(ResourceObservationError):
                    parse_ps_memory(value)

    def test_physical_and_peak_units_are_platform_explicit(self) -> None:
        self.assertEqual(
            physical_memory_bytes(
                system="Darwin",
                command_runner=lambda command: "68719476736\n",
            ),
            68_719_476_736,
        )
        self.assertEqual(
            physical_memory_bytes(
                system="Linux",
                sysconf=lambda name: {"SC_PHYS_PAGES": 100, "SC_PAGE_SIZE": 4096}[name],
            ),
            409_600,
        )
        usage = lambda _: SimpleNamespace(ru_maxrss=2048)
        self.assertEqual(current_process_peak_rss_bytes(system="Darwin", usage_reader=usage), 2048)
        self.assertEqual(current_process_peak_rss_bytes(system="Linux", usage_reader=usage), 2_097_152)

    def test_current_snapshot_separates_rss_virtual_peak_and_physical(self) -> None:
        def command(command: list[str]) -> str:
            if command[0] == "ps":
                return "1024 131072\n"
            if command == ["sysctl", "-n", "hw.memsize"]:
                return "68719476736\n"
            raise AssertionError(command)

        value = capture_process_snapshot(
            os.getpid(),
            system="Darwin",
            command_runner=command,
            usage_reader=lambda _: SimpleNamespace(ru_maxrss=4096),
            now=lambda: datetime(2026, 8, 11, 0, 0, tzinfo=timezone.utc),
        )
        validate_snapshot(value)
        self.assertEqual(value["rss_bytes"], 1_048_576)
        self.assertEqual(value["virtual_size_bytes"], 134_217_728)
        self.assertEqual(value["peak_rss_bytes"], 4096)
        self.assertEqual(value["physical_memory_bytes"], 68_719_476_736)
        self.assertFalse(value["interpretation"]["historical_99gb_cause_established"])

    def test_external_pid_does_not_claim_a_peak(self) -> None:
        def command(command: list[str]) -> str:
            return "1 2\n" if command[0] == "ps" else "1024\n"

        value = capture_process_snapshot(
            os.getpid() + 100_000,
            system="Darwin",
            command_runner=command,
            now=lambda: datetime(2026, 8, 11, tzinfo=timezone.utc),
        )
        self.assertIsNone(value["peak_rss_bytes"])
        self.assertEqual(value["peak_rss_scope"], "unavailable-for-external-pid")

    def test_sampling_reports_only_observed_maxima(self) -> None:
        values = []
        for index, rss in enumerate((100, 300, 200)):
            values.append(
                {
                    "schema": "agent-research-resource-snapshot-v1",
                    "timestamp_utc": f"2026-08-11T00:00:0{index}Z",
                    "platform": "Darwin",
                    "pid": 7,
                    "rss_bytes": rss,
                    "virtual_size_bytes": 1000 + index,
                    "peak_rss_bytes": None,
                    "peak_rss_scope": "unavailable-for-external-pid",
                    "physical_memory_bytes": 64_000,
                    "rss_to_physical_ratio": float(rss / 64_000),
                    "virtual_to_physical_ratio": float((1000 + index) / 64_000),
                    "units": "bytes",
                    "sources": {},
                    "interpretation": explain_memory_accounting(),
                }
            )
        sleeps: list[float] = []
        summary = sample_process(
            7,
            sample_count=3,
            interval_seconds=0.25,
            capture=lambda _: values.pop(0),
            sleeper=sleeps.append,
        )
        self.assertEqual(summary["max_observed_rss_bytes"], 300)
        self.assertEqual(summary["max_observed_virtual_size_bytes"], 1002)
        self.assertEqual(sleeps, [0.25, 0.25])

    def test_explanation_does_not_retroactively_diagnose_99gb(self) -> None:
        value = explain_memory_accounting()
        self.assertTrue(value["address_space_can_exceed_physical_memory"])
        self.assertTrue(value["virtual_size_is_not_resident_memory"])
        self.assertFalse(value["historical_99gb_cause_established"])


if __name__ == "__main__":
    unittest.main()
