"""Small, dependency-free process memory observations.

The module deliberately separates resident bytes, virtual address-space bytes,
and the current process high-water mark.  Those values answer different
questions and must not be presented as interchangeable measurements.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timezone
import os
import platform
import resource
import subprocess
import time
from typing import Any


SCHEMA = "agent-research-resource-snapshot-v1"
SUMMARY_SCHEMA = "agent-research-resource-sample-summary-v1"


class ResourceObservationError(RuntimeError):
    """Raised when an operating-system counter cannot be read safely."""


def _positive_int(value: object, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ResourceObservationError(f"{label} must be a positive integer")
    return value


def parse_ps_memory(text: str) -> tuple[int, int]:
    """Parse the single RSS/VSZ row emitted by BSD or procps ``ps``.

    Both implementations document these columns in KiB.  The result is
    converted to bytes at the boundary so every persisted field carries an
    explicit byte unit.
    """

    rows = [line.strip() for line in text.splitlines() if line.strip()]
    if len(rows) != 1:
        raise ResourceObservationError("ps must return exactly one memory row")
    fields = rows[0].split()
    if len(fields) != 2 or not all(field.isascii() and field.isdigit() for field in fields):
        raise ResourceObservationError("ps memory row must contain RSS_KiB and VSZ_KiB")
    rss_kib, virtual_kib = (int(field) for field in fields)
    if rss_kib <= 0 or virtual_kib <= 0:
        raise ResourceObservationError("ps memory counters must be positive")
    return rss_kib * 1024, virtual_kib * 1024


def _completed_stdout(command: list[str]) -> str:
    result = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def physical_memory_bytes(
    *,
    system: str | None = None,
    command_runner: Callable[[list[str]], str] = _completed_stdout,
    sysconf: Callable[[str], int] = os.sysconf,
) -> int:
    """Return installed physical memory without importing numeric runtimes."""

    current_system = platform.system() if system is None else system
    if current_system == "Darwin":
        value = command_runner(["sysctl", "-n", "hw.memsize"]).strip()
        if not value.isascii() or not value.isdigit():
            raise ResourceObservationError("sysctl hw.memsize is not an integer")
        return _positive_int(int(value), "physical memory")
    if current_system == "Linux":
        pages = _positive_int(int(sysconf("SC_PHYS_PAGES")), "physical pages")
        page_size = _positive_int(int(sysconf("SC_PAGE_SIZE")), "page size")
        return pages * page_size
    raise ResourceObservationError(f"unsupported operating system: {current_system}")


def current_process_peak_rss_bytes(
    *,
    system: str | None = None,
    usage_reader: Callable[[int], Any] = resource.getrusage,
) -> int:
    """Normalize ``ru_maxrss`` to bytes for the current process.

    Darwin reports bytes; Linux reports KiB.  This value is a process
    high-water mark, not a snapshot and not a system-wide peak.
    """

    current_system = platform.system() if system is None else system
    raw = usage_reader(resource.RUSAGE_SELF).ru_maxrss
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or raw <= 0:
        raise ResourceObservationError("ru_maxrss must be a positive number")
    value = int(raw)
    if current_system == "Darwin":
        return value
    if current_system == "Linux":
        return value * 1024
    raise ResourceObservationError(f"unsupported operating system: {current_system}")


def explain_memory_accounting() -> dict[str, Any]:
    """Return stable interpretation rules used by the CLI and reports."""

    return {
        "address_space_can_exceed_physical_memory": True,
        "historical_99gb_cause_established": False,
        "peak_rss_is_a_high_water_mark_not_current_usage": True,
        "rss_is_resident_memory_at_the_sample_time": True,
        "shared_compressed_swap_gpu_and_allocator_components_separable_here": False,
        "virtual_size_is_not_resident_memory": True,
        "why_99gb_can_appear_on_64gb": [
            "virtual address space reserves mappings without keeping every byte resident",
            "shared mappings and unified-memory or driver accounting may be attributed differently by tools",
            "compressed or swapped pages and allocator reservations make one UI number differ from RSS",
        ],
        "required_next_run_evidence": [
            "sampled rss_bytes",
            "sampled virtual_size_bytes",
            "current-process peak_rss_bytes when available",
            "physical_memory_bytes",
            "the exact command and wall time",
        ],
    }


def capture_process_snapshot(
    pid: int | None = None,
    *,
    system: str | None = None,
    command_runner: Callable[[list[str]], str] = _completed_stdout,
    sysconf: Callable[[str], int] = os.sysconf,
    usage_reader: Callable[[int], Any] = resource.getrusage,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> dict[str, Any]:
    """Capture one explicit-unit process memory snapshot."""

    current_pid = os.getpid()
    target_pid = current_pid if pid is None else _positive_int(pid, "pid")
    current_system = platform.system() if system is None else system
    ps_text = command_runner(
        ["ps", "-o", "rss=,vsz=", "-p", str(target_pid)]
    )
    rss_bytes, virtual_bytes = parse_ps_memory(ps_text)
    physical_bytes = physical_memory_bytes(
        system=current_system,
        command_runner=command_runner,
        sysconf=sysconf,
    )
    timestamp = now()
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ResourceObservationError("timestamp must be timezone-aware")
    peak = None
    if target_pid == current_pid:
        peak = current_process_peak_rss_bytes(
            system=current_system,
            usage_reader=usage_reader,
        )
    return {
        "schema": SCHEMA,
        "timestamp_utc": timestamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "platform": current_system,
        "pid": target_pid,
        "rss_bytes": rss_bytes,
        "virtual_size_bytes": virtual_bytes,
        "peak_rss_bytes": peak,
        "peak_rss_scope": "current-process" if peak is not None else "unavailable-for-external-pid",
        "physical_memory_bytes": physical_bytes,
        "rss_to_physical_ratio": round(rss_bytes / physical_bytes, 12),
        "virtual_to_physical_ratio": round(virtual_bytes / physical_bytes, 12),
        "units": "bytes",
        "sources": {
            "rss_and_virtual_size": "ps rss/vsz (KiB converted to bytes)",
            "physical_memory": "hw.memsize" if current_system == "Darwin" else "sysconf",
            "peak_rss": "getrusage(RUSAGE_SELF)" if peak is not None else None,
        },
        "interpretation": explain_memory_accounting(),
    }


def validate_snapshot(value: Mapping[str, Any]) -> None:
    expected_keys = {
        "schema", "timestamp_utc", "platform", "pid", "rss_bytes",
        "virtual_size_bytes", "peak_rss_bytes", "peak_rss_scope",
        "physical_memory_bytes", "rss_to_physical_ratio",
        "virtual_to_physical_ratio", "units", "sources", "interpretation",
    }
    if set(value) != expected_keys or value["schema"] != SCHEMA or value["units"] != "bytes":
        raise ResourceObservationError("snapshot schema differs")
    for key in ("pid", "rss_bytes", "virtual_size_bytes", "physical_memory_bytes"):
        _positive_int(value[key], key)
    peak = value["peak_rss_bytes"]
    if peak is not None:
        _positive_int(peak, "peak_rss_bytes")
    for key in ("rss_to_physical_ratio", "virtual_to_physical_ratio"):
        if type(value[key]) is not float or value[key] < 0:
            raise ResourceObservationError(f"{key} must be a nonnegative float")
    if value["interpretation"] != explain_memory_accounting():
        raise ResourceObservationError("snapshot interpretation differs")


def sample_process(
    pid: int,
    *,
    sample_count: int,
    interval_seconds: float,
    capture: Callable[[int], Mapping[str, Any]] = capture_process_snapshot,
    sleeper: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Sample a process repeatedly and summarize observed, not inferred, maxima."""

    target_pid = _positive_int(pid, "pid")
    requested = _positive_int(sample_count, "sample_count")
    if requested > 100_000:
        raise ResourceObservationError("sample_count exceeds the safety limit")
    if isinstance(interval_seconds, bool) or not isinstance(interval_seconds, (int, float)):
        raise ResourceObservationError("interval_seconds must be numeric")
    interval = float(interval_seconds)
    if interval < 0 or interval > 60:
        raise ResourceObservationError("interval_seconds must be between 0 and 60")
    observations: list[Mapping[str, Any]] = []
    for index in range(requested):
        snapshot = capture(target_pid)
        validate_snapshot(snapshot)
        if snapshot["pid"] != target_pid:
            raise ResourceObservationError("sample pid differs")
        observations.append(snapshot)
        if index + 1 < requested:
            sleeper(interval)
    return {
        "schema": SUMMARY_SCHEMA,
        "pid": target_pid,
        "sample_count_requested": requested,
        "sample_count_observed": len(observations),
        "interval_seconds": interval,
        "first_timestamp_utc": observations[0]["timestamp_utc"],
        "last_timestamp_utc": observations[-1]["timestamp_utc"],
        "max_observed_rss_bytes": max(item["rss_bytes"] for item in observations),
        "max_observed_virtual_size_bytes": max(
            item["virtual_size_bytes"] for item in observations
        ),
        "physical_memory_bytes": observations[0]["physical_memory_bytes"],
        "interpretation": explain_memory_accounting(),
    }
