"""Deterministic raw-free table and SVG for the committed CountingEnv sweep."""

from __future__ import annotations

import hashlib
import html
import json
import os
from pathlib import Path
import stat
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]
INPUT_RELATIVE_PATH = "experiments/threshold/counting_env_threshold_sweep.v2.json"
MARKDOWN_RELATIVE_PATH = "experiments/threshold/counting_env_threshold_sweep.v2.md"
SVG_RELATIVE_PATH = "experiments/threshold/counting_env_threshold_sweep.v2.svg"
EXPECTED_INPUT_FILE_SHA256 = "c362de86db1413124c4c1bc5f682ccdc8964dbebd80c9d46a8d925d534ed28ca"
EXPECTED_INPUT_SEMANTIC_SHA256 = "45faab2ee9bd08a70763a8697e1b9a9e0fc0d8603a3de86822a201be052a0490"
THRESHOLDS = tuple(f"{index / 10:.1f}" for index in range(11))


class CountingThresholdReportError(RuntimeError):
    """The committed threshold result or deterministic rendering differs."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def semantic_sha256(value: Mapping[str, Any]) -> str:
    body = {key: item for key, item in value.items() if key != "semantic_sha256"}
    return hashlib.sha256(canonical_json_bytes(body)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_file(path: Path, root: Path, label: str) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise CountingThresholdReportError(f"{label} escapes project root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(cursor.lstat().st_mode):
                raise CountingThresholdReportError(f"{label} contains a symlink")
    if not path.is_file():
        raise CountingThresholdReportError(f"{label} is not a regular file")


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise CountingThresholdReportError(f"cannot read threshold result: {error}") from error
    if type(value) is not dict:
        raise CountingThresholdReportError("threshold result must be an object")
    return value


def _require_int(value: Any, label: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise CountingThresholdReportError(f"{label} differs")
    return value


def load_result(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    path = root / INPUT_RELATIVE_PATH
    _assert_file(path, root, "threshold result")
    value = _load_json(path)
    if (
        sha256_file(path) != EXPECTED_INPUT_FILE_SHA256
        or value.get("semantic_sha256") != EXPECTED_INPUT_SEMANTIC_SHA256
        or semantic_sha256(value) != EXPECTED_INPUT_SEMANTIC_SHA256
        or value.get("artifact_namespace") != "phase5-counting-threshold-sweep-v2"
        or value.get("scope") != "phase5-qwen3-counting-threshold-sweep-result-v2"
        or value.get("status") != "complete"
    ):
        raise CountingThresholdReportError("threshold result identity differs")
    dataset = value.get("dataset")
    metrics = value.get("metrics")
    if (
        type(dataset) is not dict
        or dataset.get("assigned_count") != 55
        or dataset.get("label_zero_count") != 40
        or dataset.get("label_one_count") != 15
        or type(metrics) is not dict
        or metrics.get("threshold_count") != 11
    ):
        raise CountingThresholdReportError("threshold result population differs")
    points = metrics.get("points")
    if type(points) is not list or len(points) != 11:
        raise CountingThresholdReportError("threshold result point inventory differs")
    for point, threshold in zip(points, THRESHOLDS, strict=True):
        if type(point) is not dict or point.get("threshold") != threshold:
            raise CountingThresholdReportError("threshold result order differs")
        assigned = _require_int(point.get("assigned_count"), "assigned count", minimum=1)
        success = _require_int(point.get("success_count"), "success count")
        failure = _require_int(point.get("failure_count"), "failure count")
        tool = _require_int(point.get("tool_call_count"), "tool-call count")
        direct = _require_int(point.get("direct_count"), "direct count")
        input_tokens = _require_int(
            point.get("selected_action_input_tokens"), "selected input tokens"
        )
        output_tokens = _require_int(
            point.get("selected_action_generated_tokens"), "selected output tokens"
        )
        seconds = point.get("selected_action_generation_seconds_sum")
        decision = point.get("decision_metrics")
        confusion = decision.get("confusion_tn_fp_fn_tp") if type(decision) is dict else None
        if (
            assigned != 55
            or success + failure != assigned
            or tool + direct != assigned
            or type(seconds) is not float
            or not 0.0 <= seconds
            or type(confusion) is not list
            or len(confusion) != 4
            or any(type(item) is not int or item < 0 for item in confusion)
            or sum(confusion) != assigned
            or input_tokens < 0
            or output_tokens < 0
        ):
            raise CountingThresholdReportError("threshold result point algebra differs")
    if value.get("boundaries", {}).get("winner_threshold_selected") is not False:
        raise CountingThresholdReportError("threshold result selected a winner")
    return value


def _points(value: Mapping[str, Any]) -> Sequence[Mapping[str, Any]]:
    return value["metrics"]["points"]


def render_markdown(value: Mapping[str, Any]) -> bytes:
    lines = [
        "# CountingEnv saved-probe threshold trade-off",
        "",
        f"- Source file SHA-256: `{EXPECTED_INPUT_FILE_SHA256}`",
        f"- Source semantic SHA-256: `{EXPECTED_INPUT_SEMANTIC_SHA256}`",
        "- Population: model-selection validation `CountingEnv`, binary-valid 55 rows (label 0=40, label 1=15)",
        "- Rule: route TOOL iff saved candidate-4 class-1 probability is greater than or equal to threshold",
        "- This report shows every preregistered point and does not select or recommend a winner threshold.",
        "",
        "| Threshold | Success | Tool | Direct | TN / FP / FN / TP | Selected input tokens | Selected output tokens | Seconds proxy |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for point in _points(value):
        confusion = " / ".join(str(item) for item in point["decision_metrics"]["confusion_tn_fp_fn_tp"])
        lines.append(
            "| {threshold} | {success}/55 ({rate:.1%}) | {tool} | {direct} | {confusion} | "
            "{input_tokens} | {output_tokens} | {seconds:.6f} |".format(
                threshold=point["threshold"],
                success=point["success_count"],
                rate=point["assigned_task_success_rate"],
                tool=point["tool_call_count"],
                direct=point["direct_count"],
                confusion=confusion,
                input_tokens=point["selected_action_input_tokens"],
                output_tokens=point["selected_action_generated_tokens"],
                seconds=point["selected_action_generation_seconds_sum"],
            )
        )
    lines.extend([
        "",
        "## Reading boundary",
        "",
        "Thresholds 0.0 through 0.3 all have 55/55 assigned success while tool-call count falls from 55 to 25. "
        "Threshold 0.4 has 54/55 success with 22 tool calls, and the frozen 0.5 decision has 48/55 with 13 tool calls. "
        "These are descriptive points, not a post-hoc threshold selection.",
        "",
        "The token and seconds columns sum already-observed shared-action generation fields for rows routed to TOOL. "
        "They are counterfactual proxies, not measured end-to-end policy latency or dollar cost. All shared actions in this "
        "bounded three-tool pilot executed correctly, so this curve must not be generalized beyond this development slice.",
        "",
    ])
    return "\n".join(lines).encode("utf-8")


def _polyline(points: Sequence[tuple[float, float]]) -> str:
    return " ".join(f"{x:.2f},{y:.2f}" for x, y in points)


def render_svg(value: Mapping[str, Any]) -> bytes:
    points = list(_points(value))
    left, right = 100.0, 900.0
    top_a, bottom_a = 105.0, 285.0
    top_b, bottom_b = 385.0, 565.0

    def x(index: int) -> float:
        return left + (right - left) * index / 10

    def success_y(count: int) -> float:
        return bottom_a - (count - 40) * (bottom_a - top_a) / 15

    def tool_y(count: int) -> float:
        return bottom_b - count * (bottom_b - top_b) / 55

    success_line = [(x(index), success_y(point["success_count"])) for index, point in enumerate(points)]
    tool_line = [(x(index), tool_y(point["tool_call_count"])) for index, point in enumerate(points)]
    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="650" viewBox="0 0 1000 650" role="img" aria-labelledby="title desc">',
        '<title id="title">CountingEnv threshold trade-off</title>',
        '<desc id="desc">All eleven preregistered thresholds, with assigned success and tool-call count shown in separate panels. No winner is selected.</desc>',
        '<rect width="1000" height="650" fill="#ffffff"/>',
        '<text x="50" y="42" font-family="system-ui, sans-serif" font-size="24" font-weight="700" fill="#172033">CountingEnv saved-probe threshold trade-off</text>',
        '<text x="50" y="68" font-family="system-ui, sans-serif" font-size="13" fill="#526078">Validation slice: 55 rows · all 11 preregistered points · no winner selected</text>',
    ]
    for y, label in ((top_a, "55"), (bottom_a, "40"), (top_b, "55"), (bottom_b, "0")):
        elements.append(f'<line x1="{left:.0f}" y1="{y:.0f}" x2="{right:.0f}" y2="{y:.0f}" stroke="#d9dfeb" stroke-width="1"/>')
        elements.append(f'<text x="88" y="{y + 4:.0f}" text-anchor="end" font-family="system-ui, sans-serif" font-size="12" fill="#667085">{label}</text>')
    elements.extend([
        f'<text x="50" y="{top_a - 18:.0f}" font-family="system-ui, sans-serif" font-size="15" font-weight="600" fill="#172033">Assigned success (count / 55)</text>',
        f'<text x="50" y="{top_b - 18:.0f}" font-family="system-ui, sans-serif" font-size="15" font-weight="600" fill="#172033">Tool calls (count / 55)</text>',
        f'<polyline fill="none" stroke="#1d4ed8" stroke-width="3" stroke-linejoin="round" stroke-linecap="round" points="{_polyline(success_line)}"/>',
        f'<polyline fill="none" stroke="#d97706" stroke-width="3" stroke-linejoin="round" stroke-linecap="round" points="{_polyline(tool_line)}"/>',
    ])
    for index, point in enumerate(points):
        x_value = x(index)
        sy = success_y(point["success_count"])
        ty = tool_y(point["tool_call_count"])
        elements.extend([
            f'<circle cx="{x_value:.2f}" cy="{sy:.2f}" r="5" fill="#1d4ed8"/>',
            f'<text x="{x_value:.2f}" y="{sy - 10:.2f}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="11" fill="#1d4ed8">{point["success_count"]}</text>',
            f'<circle cx="{x_value:.2f}" cy="{ty:.2f}" r="5" fill="#d97706"/>',
            f'<text x="{x_value:.2f}" y="{ty - 10:.2f}" text-anchor="middle" font-family="system-ui, sans-serif" font-size="11" fill="#9a5b05">{point["tool_call_count"]}</text>',
            f'<text x="{x_value:.2f}" y="590" text-anchor="middle" font-family="system-ui, sans-serif" font-size="12" fill="#344054">{html.escape(point["threshold"])}</text>',
        ])
    elements.extend([
        '<text x="500" y="618" text-anchor="middle" font-family="system-ui, sans-serif" font-size="13" fill="#526078">Threshold (TOOL iff p₁ ≥ threshold)</text>',
        '<text x="950" y="640" text-anchor="end" font-family="system-ui, sans-serif" font-size="11" fill="#667085">Token/time values are proxies; see Markdown report for scope limits.</text>',
        '</svg>',
        '',
    ])
    return "\n".join(elements).encode("utf-8")


def _write_exclusive(path: Path, payload: bytes) -> None:
    if path.exists() or path.is_symlink():
        raise CountingThresholdReportError(f"refusing to overwrite {path.name}")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(descriptor, "wb", closefd=True) as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def write_outputs(
    markdown: bytes, svg: bytes, root: Path = PROJECT_ROOT
) -> tuple[Path, Path]:
    markdown_path = root / MARKDOWN_RELATIVE_PATH
    svg_path = root / SVG_RELATIVE_PATH
    expected = ((markdown_path, markdown), (svg_path, svg))
    existing = [path.exists() or path.is_symlink() for path, _ in expected]
    if any(existing):
        if all(
            path.is_file() and not path.is_symlink() and path.read_bytes() == payload
            for path, payload in expected
        ):
            return markdown_path, svg_path
        raise CountingThresholdReportError("refusing to overwrite partial or different report")
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    candidates = [
        (path.with_name(f".{path.name}.candidate"), path, payload)
        for path, payload in expected
    ]
    if any(candidate.exists() or candidate.is_symlink() for candidate, _, _ in candidates):
        raise CountingThresholdReportError("orphan report candidate exists")
    try:
        for candidate, _, payload in candidates:
            _write_exclusive(candidate, payload)
        for candidate, destination, _ in candidates:
            try:
                os.link(candidate, destination, follow_symlinks=False)
            except FileExistsError as error:
                raise CountingThresholdReportError("report publish lost no-clobber race") from error
    finally:
        for candidate, _, _ in candidates:
            if candidate.exists():
                candidate.unlink()
    descriptor = os.open(markdown_path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return markdown_path, svg_path


def build(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    value = load_result(root)
    markdown = render_markdown(value)
    svg = render_svg(value)
    markdown_path, svg_path = write_outputs(markdown, svg, root)
    return {
        "markdown_file_sha256": sha256_file(markdown_path),
        "markdown_size_bytes": markdown_path.stat().st_size,
        "source_file_sha256": EXPECTED_INPUT_FILE_SHA256,
        "svg_file_sha256": sha256_file(svg_path),
        "svg_size_bytes": svg_path.stat().st_size,
        "threshold_count": 11,
    }


def verify(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    value = load_result(root)
    markdown_path = root / MARKDOWN_RELATIVE_PATH
    svg_path = root / SVG_RELATIVE_PATH
    _assert_file(markdown_path, root, "threshold Markdown")
    _assert_file(svg_path, root, "threshold SVG")
    if (
        markdown_path.read_bytes() != render_markdown(value)
        or svg_path.read_bytes() != render_svg(value)
    ):
        raise CountingThresholdReportError("deterministic threshold rendering differs")
    return {
        "markdown_file_sha256": sha256_file(markdown_path),
        "markdown_size_bytes": markdown_path.stat().st_size,
        "source_file_sha256": EXPECTED_INPUT_FILE_SHA256,
        "svg_file_sha256": sha256_file(svg_path),
        "svg_size_bytes": svg_path.stat().st_size,
        "threshold_count": 11,
    }
