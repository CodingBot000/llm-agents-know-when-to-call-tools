"""One-shot acquisition and content-blind indexing for the pinned BFCL source."""

from __future__ import annotations

from collections import Counter
import ctypes
from dataclasses import dataclass
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener
import warnings

from agent_tool_reliability.evaluation import bfcl_confirmation_source_contract as contract


PROJECT_ROOT = Path(__file__).resolve().parents[3]
EXPECTED_CONTRACT_COMMIT = "d9740507150acbf48e93f24624b3013950f188e0"
EXPECTED_CONTRACT_SHA256 = "ad99adbd789d9c61d322ea66cddd8317bdc811da01e17d899a6c01e9b47c8d00"
IMPLEMENTATION_RELATIVE_PATHS = (
    "scripts/materialize_bfcl_confirmation_source.py",
    "src/agent_tool_reliability/evaluation/bfcl_confirmation_source.py",
)

MARKER_NAME = "attempt.v1.json"
INDEX_NAME = "index.v1.json"
REPORT_NAME = "report.v1.json"
MARKER_STATUS = "bfcl_confirmation_source_access_boundary_armed"
INDEX_SCOPE = "phase11-bfcl-confirmation-source-index-v1"
REPORT_SCOPE = "phase11-bfcl-confirmation-source-report-v1"
MANIFEST_SCOPE = "phase11-bfcl-confirmation-source-manifest-v1"

FORBIDDEN_TRACKED_KEYS = frozenset({
    "answer", "answers", "available_functions", "content", "function", "functions",
    "ground_truth", "instruction", "instructions", "prompt", "prompts", "query",
    "question", "questions", "raw", "raw_row", "record", "records", "response",
    "row", "row_id", "row_ids", "rows", "task", "task_id", "task_ids", "tool",
    "tools", "user_message",
})


class BFCLConfirmationSourceError(RuntimeError):
    """BFCL source access, provenance, schema, or persistence differs."""


@dataclass(frozen=True)
class FileSnapshot:
    relative_path: str
    file_sha256: str
    git_blob_sha1: str | None
    size_bytes: int


@dataclass(frozen=True)
class SourcePaths:
    project_root: Path
    raw_directory: Path
    candidate_directory: Path
    attempt_marker: Path
    candidate_index: Path
    candidate_report: Path
    final_directory: Path
    final_index: Path
    final_report: Path
    tracked_manifest: Path

    @classmethod
    def production(cls, project_root: Path = PROJECT_ROOT) -> "SourcePaths":
        root = project_root.resolve()
        candidate = root / contract.CANDIDATE_DIRECTORY_RELATIVE_PATH
        final = root / contract.FINAL_DIRECTORY_RELATIVE_PATH
        return cls(
            project_root=root,
            raw_directory=root / contract.RAW_DIRECTORY_RELATIVE_PATH,
            candidate_directory=candidate,
            attempt_marker=candidate / MARKER_NAME,
            candidate_index=candidate / INDEX_NAME,
            candidate_report=candidate / REPORT_NAME,
            final_directory=final,
            final_index=final / INDEX_NAME,
            final_report=final / REPORT_NAME,
            tracked_manifest=root / contract.TRACKED_MANIFEST_RELATIVE_PATH,
        )

    @classmethod
    def synthetic(cls, root: Path) -> "SourcePaths":
        resolved = root.resolve()
        project = PROJECT_ROOT.resolve()
        if resolved == project or resolved in project.parents or project in resolved.parents:
            raise BFCLConfirmationSourceError("synthetic root overlaps project root")
        candidate = resolved / "processed" / ".bfcl-source.candidate"
        final = resolved / "processed" / "bfcl-source.v1"
        return cls(
            project_root=resolved,
            raw_directory=resolved / "raw",
            candidate_directory=candidate,
            attempt_marker=candidate / MARKER_NAME,
            candidate_index=candidate / INDEX_NAME,
            candidate_report=candidate / REPORT_NAME,
            final_directory=final,
            final_index=final / INDEX_NAME,
            final_report=final / REPORT_NAME,
            tracked_manifest=resolved / "manifest.v1.json",
        )

    def raw_file(self, relative_path: str) -> Path:
        parsed = PurePosixPath(relative_path)
        if parsed.is_absolute() or "." in parsed.parts or ".." in parsed.parts:
            raise BFCLConfirmationSourceError("remote file path is not canonical")
        return self.raw_directory.joinpath(*parsed.parts)


@dataclass(frozen=True)
class SourcePolicy:
    category_order: tuple[str, ...]
    tool_positive_categories: tuple[str, ...]
    direct_category: str
    excluded_row_ids: tuple[str, ...]
    positive_rows_per_category: int
    expected_source_rows: Mapping[str, int]
    expected_selected_direct_rows: int
    expected_selected_tool_rows: int
    expected_selected_rows: int
    selection_namespace: str
    source_revision: str
    remote_files: Mapping[str, Mapping[str, Any]]

    @property
    def total_source_rows(self) -> int:
        return sum(self.expected_source_rows.values())

    @classmethod
    def production(cls) -> "SourcePolicy":
        expected = contract.build_contract(
            implementation=contract.capture_implementation(),
            references=contract.verify_reference_files(),
        )["population_and_selection"]
        return cls(
            category_order=contract.CATEGORY_ORDER,
            tool_positive_categories=contract.TOOL_POSITIVE_CATEGORIES,
            direct_category=expected["direct_category"],
            excluded_row_ids=contract.PRIOR_EXPOSED_ROW_IDS,
            positive_rows_per_category=expected["positive_rows_per_category"],
            expected_source_rows={
                value["category"]: value["expected_rows"]
                for value in contract.REMOTE_SOURCE_FILES.values()
            },
            expected_selected_direct_rows=expected["expected_selected_direct_rows"],
            expected_selected_tool_rows=expected["expected_selected_tool_rows"],
            expected_selected_rows=expected["expected_selected_rows"],
            selection_namespace=expected["selection_namespace"],
            source_revision=contract.SOURCE_REVISION,
            remote_files=contract.REMOTE_SOURCE_FILES,
        )


@dataclass(frozen=True)
class _ProductionAuthorization:
    execution_files_sha256: str


@dataclass(frozen=True)
class SourceContext:
    contract_file_sha256: str
    execution: Mapping[str, Any]
    policy: SourcePolicy
    _authorization: object


@dataclass(frozen=True)
class ResumeDecision:
    action: str
    reason: str


@dataclass(frozen=True)
class TransactionSummary:
    action: str
    source_bytes_read: bool
    task_row_values_read: bool
    network_performed: bool
    source_rows: int
    selected_rows: int
    selected_direct_rows: int
    selected_tool_rows: int
    manifest_file_sha256: str | None
    manifest_semantic_sha256: str | None


def _validate_policy(policy: SourcePolicy) -> None:
    if (
        type(policy.category_order) is not tuple
        or not policy.category_order
        or any(type(item) is not str or not item for item in policy.category_order)
        or len(set(policy.category_order)) != len(policy.category_order)
        or type(policy.tool_positive_categories) is not tuple
        or set(policy.tool_positive_categories)
        != set(policy.category_order) - {policy.direct_category}
        or policy.direct_category not in policy.category_order
        or type(policy.excluded_row_ids) is not tuple
        or not policy.excluded_row_ids
        or any(type(item) is not str or not item for item in policy.excluded_row_ids)
        or len(set(policy.excluded_row_ids)) != len(policy.excluded_row_ids)
        or type(policy.positive_rows_per_category) is not int
        or policy.positive_rows_per_category <= 0
        or type(policy.selection_namespace) is not str
        or not policy.selection_namespace
        or not _is_hex(policy.source_revision, 40)
    ):
        raise BFCLConfirmationSourceError("source policy identity differs")
    if (
        type(policy.expected_source_rows) is not dict
        or set(policy.expected_source_rows) != set(policy.category_order)
        or any(type(value) is not int or value <= 0 for value in policy.expected_source_rows.values())
        or type(policy.expected_selected_direct_rows) is not int
        or type(policy.expected_selected_tool_rows) is not int
        or type(policy.expected_selected_rows) is not int
        or policy.expected_selected_direct_rows
        != policy.expected_source_rows[policy.direct_category] - len(policy.excluded_row_ids)
        or policy.expected_selected_tool_rows
        != policy.positive_rows_per_category * len(policy.tool_positive_categories)
        or policy.expected_selected_rows
        != policy.expected_selected_direct_rows + policy.expected_selected_tool_rows
    ):
        raise BFCLConfirmationSourceError("source policy counts differ")
    if type(policy.remote_files) is not dict or len(policy.remote_files) != len(
        policy.category_order
    ):
        raise BFCLConfirmationSourceError("source policy file inventory differs")
    categories: set[str] = set()
    for relative_path, metadata in policy.remote_files.items():
        parsed = PurePosixPath(relative_path)
        if (
            type(relative_path) is not str
            or not relative_path
            or parsed.is_absolute()
            or "." in parsed.parts
            or ".." in parsed.parts
            or type(metadata) is not dict
        ):
            raise BFCLConfirmationSourceError("source policy path differs")
        category = metadata.get("category")
        expected_label = "direct" if category == policy.direct_category else "tool"
        if (
            category not in policy.category_order
            or category in categories
            or type(metadata.get("expected_rows")) is not int
            or metadata["expected_rows"] != policy.expected_source_rows[category]
            or type(metadata.get("size_bytes")) is not int
            or metadata["size_bytes"] <= 0
            or not _is_hex(metadata.get("git_blob_sha1"), 40)
            or metadata.get("routing_label") != expected_label
        ):
            raise BFCLConfirmationSourceError("source policy file metadata differs")
        categories.add(category)
    if categories != set(policy.category_order):
        raise BFCLConfirmationSourceError("source policy categories differ")


def _canonical(value: Any) -> bytes:
    return contract.canonical_json_bytes(value)


def _pretty(value: Any) -> bytes:
    return contract.pretty_json_bytes(value)


def _semantic(value: Mapping[str, Any]) -> str:
    return contract.semantic_sha256(value)


def _with_semantic(value: dict[str, Any]) -> dict[str, Any]:
    value["semantic_sha256"] = _semantic(value)
    return value


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return contract.sha256_file(path)


def _git_blob_sha1(payload: bytes) -> str:
    prefix = f"blob {len(payload)}\0".encode("ascii")
    return hashlib.sha1(prefix + payload).hexdigest()


def _is_hex(value: Any, length: int) -> bool:
    return type(value) is str and len(value) == length and all(
        character in "0123456789abcdef" for character in value
    )


def _run_git(args: Sequence[str], *, cwd: Path) -> str:
    result = subprocess.run(
        ["git", *args], cwd=cwd, check=False, capture_output=True, text=True
    )
    if result.returncode != 0:
        raise BFCLConfirmationSourceError(f"git {' '.join(args)} failed")
    return result.stdout.strip()


def _is_ancestor(ancestor: str, descendant: str, *, root: Path) -> bool:
    result = subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode not in {0, 1}:
        raise BFCLConfirmationSourceError("git ancestry check failed")
    return result.returncode == 0


def _require_clean(root: Path) -> None:
    if _run_git(["status", "--porcelain=v1", "--untracked-files=all"], cwd=root):
        raise BFCLConfirmationSourceError("tracked and untracked worktree must be clean")


def _assert_no_symlink(path: Path, *, root: Path, allow_missing: bool) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise BFCLConfirmationSourceError("artifact path escapes authorized root") from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        try:
            mode = os.lstat(cursor).st_mode
        except FileNotFoundError:
            if allow_missing:
                continue
            raise BFCLConfirmationSourceError(f"required path missing: {cursor}")
        if stat.S_ISLNK(mode):
            raise BFCLConfirmationSourceError(f"symlink component rejected: {cursor}")


def _relative(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError as error:
        raise BFCLConfirmationSourceError("artifact path escapes project root") from error


def _snapshot(path: Path, *, root: Path, git_blob: bool) -> FileSnapshot:
    _assert_no_symlink(path, root=root, allow_missing=False)
    if not path.is_file():
        raise BFCLConfirmationSourceError("artifact is not a regular file")
    payload = path.read_bytes()
    return FileSnapshot(
        relative_path=_relative(path, root),
        file_sha256=_sha256_bytes(payload),
        git_blob_sha1=_git_blob_sha1(payload) if git_blob else None,
        size_bytes=len(payload),
    )


def _snapshot_value(snapshot: FileSnapshot) -> dict[str, Any]:
    value: dict[str, Any] = {
        "file_sha256": snapshot.file_sha256,
        "relative_path": snapshot.relative_path,
        "size_bytes": snapshot.size_bytes,
    }
    if snapshot.git_blob_sha1 is not None:
        value["git_blob_sha1"] = snapshot.git_blob_sha1
    return value


def _source_reference(relative_path: str, snapshot: FileSnapshot) -> dict[str, Any]:
    value = _snapshot_value(snapshot)
    value["relative_path"] = relative_path
    return value


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _mkdir(path: Path, *, root: Path, parents: bool = False) -> None:
    _assert_no_symlink(path, root=root, allow_missing=True)
    path.mkdir(parents=parents, exist_ok=False)
    _assert_no_symlink(path, root=root, allow_missing=False)
    _fsync_directory(path.parent)


def _write_exclusive(path: Path, payload: bytes, *, root: Path) -> None:
    _assert_no_symlink(path.parent, root=root, allow_missing=False)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    _fsync_directory(path.parent)


def _write_no_clobber(path: Path, payload: bytes, *, root: Path) -> None:
    _assert_no_symlink(path.parent, root=root, allow_missing=False)
    if path.exists() or path.is_symlink():
        if path.is_file() and not path.is_symlink() and path.read_bytes() == payload:
            return
        raise BFCLConfirmationSourceError("refusing to overwrite tracked manifest")
    with NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".candidate",
        delete=False,
    ) as handle:
        candidate = Path(handle.name)
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        try:
            os.link(candidate, path, follow_symlinks=False)
        except FileExistsError as error:
            if not path.is_file() or path.is_symlink() or path.read_bytes() != payload:
                raise BFCLConfirmationSourceError("manifest publish lost race") from error
        _fsync_directory(path.parent)
    finally:
        candidate.unlink(missing_ok=True)


def _rename_directory_no_replace(source: Path, destination: Path) -> None:
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        function = libc.renamex_np
        function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        function.restype = ctypes.c_int
        result = function(os.fsencode(source), os.fsencode(destination), 0x00000004)
        if result == 0:
            return
        number = ctypes.get_errno()
        if number == errno.EEXIST or destination.exists() or destination.is_symlink():
            raise BFCLConfirmationSourceError("competing final directory appeared")
        raise BFCLConfirmationSourceError(
            f"exclusive directory rename failed: errno={number}"
        )
    if destination.exists() or destination.is_symlink():  # pragma: no cover
        raise BFCLConfirmationSourceError("competing final directory appeared")
    os.rename(source, destination)  # pragma: no cover


def _capture_execution_files(root: Path) -> dict[str, dict[str, Any]]:
    values = {}
    for relative_path in IMPLEMENTATION_RELATIVE_PATHS:
        snapshot = _snapshot(root / relative_path, root=root, git_blob=False)
        values[relative_path] = _snapshot_value(snapshot)
    return values


def _capture_execution_files_at_commit(
    root: Path, commit_sha: str
) -> dict[str, dict[str, Any]]:
    values = {}
    for relative_path in IMPLEMENTATION_RELATIVE_PATHS:
        result = subprocess.run(
            ["git", "show", f"{commit_sha}:{relative_path}"],
            cwd=root,
            check=False,
            capture_output=True,
        )
        if result.returncode != 0:
            raise BFCLConfirmationSourceError(
                "stored execution source is absent from its Git commit"
            )
        payload = result.stdout
        values[relative_path] = {
            "file_sha256": _sha256_bytes(payload),
            "relative_path": relative_path,
            "size_bytes": len(payload),
        }
    return values


def _capture_execution(root: Path, *, require_clean: bool) -> dict[str, Any]:
    if require_clean:
        _require_clean(root)
    if not _is_ancestor(EXPECTED_CONTRACT_COMMIT, "HEAD", root=root):
        raise BFCLConfirmationSourceError("source contract commit is not an ancestor")
    head = _run_git(["rev-parse", "HEAD"], cwd=root)
    if head == EXPECTED_CONTRACT_COMMIT:
        raise BFCLConfirmationSourceError("runner must be committed after source contract")
    files = _capture_execution_files(root)
    return {
        "contract_commit": EXPECTED_CONTRACT_COMMIT,
        "execution_commit": head,
        "execution_files": files,
        "execution_files_sha256": _sha256_bytes(_canonical(files)),
        "execution_tree": _run_git(["rev-parse", "HEAD^{tree}"], cwd=root),
        "worktree_clean_before_attempt": require_clean,
    }


def verify_production_context(*, require_clean: bool) -> SourceContext:
    root = PROJECT_ROOT.resolve()
    contract.load_and_validate_contract(root / contract.CONTRACT_RELATIVE_PATH)
    if _sha256_file(root / contract.CONTRACT_RELATIVE_PATH) != EXPECTED_CONTRACT_SHA256:
        raise BFCLConfirmationSourceError("BFCL source contract hash differs")
    execution = _capture_execution(root, require_clean=require_clean)
    authorization = _ProductionAuthorization(execution["execution_files_sha256"])
    policy = SourcePolicy.production()
    _validate_policy(policy)
    return SourceContext(
        contract_file_sha256=EXPECTED_CONTRACT_SHA256,
        execution=execution,
        policy=policy,
        _authorization=authorization,
    )


def assert_production_context_unchanged(
    context: SourceContext, *, require_clean: bool
) -> None:
    token = context._authorization
    if type(token) is not _ProductionAuthorization:
        raise BFCLConfirmationSourceError("production context is unauthorized")
    if token.execution_files_sha256 != context.execution.get("execution_files_sha256"):
        raise BFCLConfirmationSourceError("production authorization differs")
    if context.contract_file_sha256 != EXPECTED_CONTRACT_SHA256:
        raise BFCLConfirmationSourceError("production contract identity differs")
    if context.policy != SourcePolicy.production():
        raise BFCLConfirmationSourceError("production source policy differs")
    current = _capture_execution(PROJECT_ROOT, require_clean=require_clean)
    for key in ("execution_commit", "execution_tree", "execution_files"):
        if current[key] != context.execution[key]:
            raise BFCLConfirmationSourceError(
                "execution context changed during source access"
            )


def _validate_stored_execution(value: Mapping[str, Any]) -> None:
    required = {
        "contract_commit", "execution_commit", "execution_files",
        "execution_files_sha256", "execution_tree", "worktree_clean_before_attempt",
    }
    if type(value) is not dict or set(value) != required:
        raise BFCLConfirmationSourceError("stored execution schema differs")
    if value["contract_commit"] != EXPECTED_CONTRACT_COMMIT:
        raise BFCLConfirmationSourceError("stored contract commit differs")
    if value["worktree_clean_before_attempt"] is not True:
        raise BFCLConfirmationSourceError("stored clean boundary differs")
    if value["execution_files_sha256"] != _sha256_bytes(
        _canonical(value["execution_files"])
    ):
        raise BFCLConfirmationSourceError("stored execution aggregate differs")
    if (
        not _is_hex(value["execution_commit"], 40)
        or not _is_hex(value["execution_tree"], 40)
        or not _is_hex(value["execution_files_sha256"], 64)
        or value["execution_commit"] == EXPECTED_CONTRACT_COMMIT
        or not _is_ancestor(
            EXPECTED_CONTRACT_COMMIT, value["execution_commit"], root=PROJECT_ROOT
        )
        or _run_git(
            ["rev-parse", f"{value['execution_commit']}^{{tree}}"], cwd=PROJECT_ROOT
        )
        != value["execution_tree"]
    ):
        raise BFCLConfirmationSourceError("stored execution Git provenance differs")
    if not _is_ancestor(value["execution_commit"], "HEAD", root=PROJECT_ROOT):
        raise BFCLConfirmationSourceError(
            "stored execution commit is not an ancestor"
        )
    if _capture_execution_files_at_commit(
        PROJECT_ROOT, value["execution_commit"]
    ) != value["execution_files"]:
        raise BFCLConfirmationSourceError(
            "stored execution source differs from its Git commit"
        )


def _build_marker(context: SourceContext) -> dict[str, Any]:
    policy = context.policy
    return _with_semantic({
        "artifact_namespace": contract.ARTIFACT_NAMESPACE,
        "attempt_number": 1,
        "boundaries": {
            "automatic_retry_after_marker": False,
            "model_prompt_probe_or_metric_executed": False,
            "remote_body_read_before_marker": False,
            "row_value_read_before_marker": False,
        },
        "contract": {
            "file_sha256": context.contract_file_sha256,
            "relative_path": contract.CONTRACT_RELATIVE_PATH,
        },
        "execution": dict(context.execution),
        "expected": {
            "remote_file_count": len(policy.remote_files),
            "selected_direct_rows": policy.expected_selected_direct_rows,
            "selected_rows": policy.expected_selected_rows,
            "selected_tool_rows": policy.expected_selected_tool_rows,
            "source_rows": policy.total_source_rows,
        },
        "marker_version": 1,
        "scope": "phase11-bfcl-confirmation-source-attempt-v1",
        "status": MARKER_STATUS,
    })


def _load_pretty_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise BFCLConfirmationSourceError(f"cannot read {label}") from error
    if type(value) is not dict or path.read_bytes() != _pretty(value):
        raise BFCLConfirmationSourceError(f"{label} is not canonical object JSON")
    return value


def _validate_marker(value: Mapping[str, Any], context: SourceContext) -> None:
    if _canonical(value) != _canonical(_build_marker(context)):
        raise BFCLConfirmationSourceError("attempt marker differs")


def _strict_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise BFCLConfirmationSourceError("source row contains duplicate JSON key")
        value[key] = item
    return value


def _json_line(payload: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_strict_object_pairs,
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise BFCLConfirmationSourceError(f"{label} is not strict JSON") from error
    if type(value) is not dict:
        raise BFCLConfirmationSourceError(f"{label} must be an object")
    return value


def _selection_key(policy: SourcePolicy, category: str, row_id: str) -> str:
    payload = "\0".join((
        policy.selection_namespace,
        policy.source_revision,
        category,
        row_id,
    )).encode("utf-8")
    return _sha256_bytes(payload)


def _parse_rows(
    *, payload: bytes, relative_path: str, category: str
) -> list[dict[str, Any]]:
    lines = payload.splitlines()
    if not lines or any(not line.strip() for line in lines):
        raise BFCLConfirmationSourceError("source JSONL has empty rows")
    pattern = re.compile(rf"^{re.escape(category)}_[0-9]+$")
    rows = []
    for source_order, line in enumerate(lines):
        row = _json_line(line, f"{relative_path} row {source_order}")
        row_id = row.get("id")
        if type(row_id) is not str or not pattern.fullmatch(row_id):
            raise BFCLConfirmationSourceError("source row ID or category prefix differs")
        rows.append({
            "category": category,
            "row_id": row_id,
            "source_file": relative_path,
            "source_order": source_order,
        })
    return rows


def build_index(
    *, payloads: Mapping[str, bytes], snapshots: Mapping[str, FileSnapshot],
    policy: SourcePolicy,
) -> dict[str, Any]:
    _validate_policy(policy)
    if set(payloads) != set(policy.remote_files) or set(snapshots) != set(payloads):
        raise BFCLConfirmationSourceError("source payload inventory differs")
    category_to_file: dict[str, str] = {}
    rows_by_category: dict[str, list[dict[str, Any]]] = {}
    all_ids: set[str] = set()
    for relative_path, metadata in sorted(policy.remote_files.items()):
        if type(metadata) is not dict:
            raise BFCLConfirmationSourceError("source metadata schema differs")
        category = metadata.get("category")
        if category not in policy.category_order or category in category_to_file:
            raise BFCLConfirmationSourceError("source category inventory differs")
        category_to_file[category] = relative_path
        rows = _parse_rows(
            payload=payloads[relative_path],
            relative_path=relative_path,
            category=category,
        )
        if len(rows) != policy.expected_source_rows[category]:
            raise BFCLConfirmationSourceError("source category row count differs")
        for row in rows:
            if row["row_id"] in all_ids:
                raise BFCLConfirmationSourceError("source row IDs are not unique")
            all_ids.add(row["row_id"])
            row["selection_key_sha256"] = _selection_key(
                policy, category, row["row_id"]
            )
        rows_by_category[category] = rows
    if set(category_to_file) != set(policy.category_order):
        raise BFCLConfirmationSourceError("source category set differs")
    excluded = set(policy.excluded_row_ids)
    if not excluded.issubset(all_ids):
        raise BFCLConfirmationSourceError("prior-exposed row is missing")
    if any(not row_id.startswith(f"{policy.direct_category}_") for row_id in excluded):
        raise BFCLConfirmationSourceError("excluded row is outside direct category")

    records: list[dict[str, Any]] = []
    selected_counts: Counter[str] = Counter()
    for category in policy.category_order:
        eligible = [
            row for row in rows_by_category[category] if row["row_id"] not in excluded
        ]
        ranked = sorted(
            eligible, key=lambda row: (row["selection_key_sha256"], row["row_id"])
        )
        if category in policy.tool_positive_categories:
            selected = ranked[: policy.positive_rows_per_category]
            routing_label = "tool"
        elif category == policy.direct_category:
            selected = ranked
            routing_label = "direct"
        else:
            raise BFCLConfirmationSourceError("unclassified source category")
        for rank, row in enumerate(selected):
            records.append({
                **row,
                "routing_label": routing_label,
                "selection_rank": rank,
            })
            selected_counts[category] += 1

    direct_rows = selected_counts[policy.direct_category]
    tool_rows = sum(selected_counts[item] for item in policy.tool_positive_categories)
    if (
        direct_rows != policy.expected_selected_direct_rows
        or tool_rows != policy.expected_selected_tool_rows
        or len(records) != policy.expected_selected_rows
    ):
        raise BFCLConfirmationSourceError("selected population differs")
    source_counts = {
        category: len(rows_by_category[category]) for category in policy.category_order
    }
    selected_category_counts = {
        category: selected_counts[category] for category in policy.category_order
    }
    row_ids = [record["row_id"] for record in records]
    source_files = {
        key: _source_reference(key, snapshots[key]) for key in sorted(snapshots)
    }
    value = _with_semantic({
        "aggregates": {
            "selected_category_counts": selected_category_counts,
            "selected_direct_rows": direct_rows,
            "selected_rows": len(records),
            "selected_tool_rows": tool_rows,
            "source_category_counts": source_counts,
            "source_rows": sum(source_counts.values()),
        },
        "artifact_namespace": contract.ARTIFACT_NAMESPACE,
        "boundaries": {
            "content_values_used_for_selection": False,
            "failure_aware_policy_selected": False,
            "model_prompt_probe_or_metric_executed": False,
            "prior_exposed_row_selected": False,
            "tool_or_final_answer_evaluated": False,
        },
        "dataset": {
            "repository": contract.SOURCE_REPOSITORY,
            "revision": policy.source_revision,
        },
        "excluded_row_count": len(excluded),
        "index_version": 1,
        "records": records,
        "records_sha256": _sha256_bytes(_canonical(records)),
        "row_ids_sha256": _sha256_bytes(_canonical(row_ids)),
        "scope": INDEX_SCOPE,
        "selection": {
            "category_order": list(policy.category_order),
            "positive_rows_per_category": policy.positive_rows_per_category,
            "selection_key_encoding": (
                "utf-8(namespace + NUL + source_revision + NUL + category + NUL + row_id)"
            ),
            "selection_key_hash": "sha256",
            "selection_namespace": policy.selection_namespace,
        },
        "source_files": source_files,
    })
    validate_index(value, policy=policy)
    return value


def validate_index(value: Mapping[str, Any], *, policy: SourcePolicy) -> None:
    _validate_policy(policy)
    expected_keys = {
        "aggregates", "artifact_namespace", "boundaries", "dataset",
        "excluded_row_count", "index_version", "records", "records_sha256",
        "row_ids_sha256", "scope", "selection", "semantic_sha256", "source_files",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise BFCLConfirmationSourceError("source index schema differs")
    if value["semantic_sha256"] != _semantic(value):
        raise BFCLConfirmationSourceError("source index semantic hash differs")
    if (
        value["artifact_namespace"] != contract.ARTIFACT_NAMESPACE
        or value["scope"] != INDEX_SCOPE
        or type(value["index_version"]) is not int
        or value["index_version"] != 1
        or type(value["excluded_row_count"]) is not int
        or value["excluded_row_count"] != len(policy.excluded_row_ids)
    ):
        raise BFCLConfirmationSourceError("source index identity differs")
    expected_dataset = {
        "repository": contract.SOURCE_REPOSITORY,
        "revision": policy.source_revision,
    }
    expected_selection = {
        "category_order": list(policy.category_order),
        "positive_rows_per_category": policy.positive_rows_per_category,
        "selection_key_encoding": (
            "utf-8(namespace + NUL + source_revision + NUL + category + NUL + row_id)"
        ),
        "selection_key_hash": "sha256",
        "selection_namespace": policy.selection_namespace,
    }
    expected_boundaries = {
        "content_values_used_for_selection": False,
        "failure_aware_policy_selected": False,
        "model_prompt_probe_or_metric_executed": False,
        "prior_exposed_row_selected": False,
        "tool_or_final_answer_evaluated": False,
    }
    if (
        _canonical(value["dataset"]) != _canonical(expected_dataset)
        or _canonical(value["selection"]) != _canonical(expected_selection)
        or _canonical(value["boundaries"]) != _canonical(expected_boundaries)
    ):
        raise BFCLConfirmationSourceError("source index fixed policy differs")
    records = value["records"]
    if type(records) is not list or len(records) != policy.expected_selected_rows:
        raise BFCLConfirmationSourceError("source index record count differs")
    record_keys = {
        "category", "routing_label", "row_id", "selection_key_sha256",
        "selection_rank", "source_file", "source_order",
    }
    seen: set[str] = set()
    category_records: dict[str, list[Mapping[str, Any]]] = {
        category: [] for category in policy.category_order
    }
    for record in records:
        if type(record) is not dict or set(record) != record_keys:
            raise BFCLConfirmationSourceError("source index record schema differs")
        category = record["category"]
        row_id = record["row_id"]
        if (
            category not in category_records
            or type(row_id) is not str
            or row_id in seen
            or type(record["source_file"]) is not str
            or type(record["source_order"]) is not int
            or record["source_order"] < 0
            or type(record["selection_rank"]) is not int
            or record["selection_rank"] < 0
            or not _is_hex(record["selection_key_sha256"], 64)
        ):
            raise BFCLConfirmationSourceError("source index record value differs")
        expected_label = "direct" if category == policy.direct_category else "tool"
        if (
            record["routing_label"] != expected_label
            or row_id in policy.excluded_row_ids
            or record["selection_key_sha256"] != _selection_key(policy, category, row_id)
        ):
            raise BFCLConfirmationSourceError("source index routing or selection differs")
        seen.add(row_id)
        category_records[category].append(record)
    flattened = []
    for category in policy.category_order:
        items = category_records[category]
        expected_count = (
            policy.expected_selected_direct_rows
            if category == policy.direct_category
            else policy.positive_rows_per_category
        )
        if len(items) != expected_count:
            raise BFCLConfirmationSourceError("source index category selection differs")
        if [item["selection_rank"] for item in items] != list(range(len(items))):
            raise BFCLConfirmationSourceError("source index selection ranks differ")
        if [(item["selection_key_sha256"], item["row_id"]) for item in items] != sorted(
            (item["selection_key_sha256"], item["row_id"]) for item in items
        ):
            raise BFCLConfirmationSourceError("source index selection order differs")
        flattened.extend(items)
    if records != flattened:
        raise BFCLConfirmationSourceError("source index category order differs")
    if value["records_sha256"] != _sha256_bytes(_canonical(records)):
        raise BFCLConfirmationSourceError("source index record digest differs")
    if value["row_ids_sha256"] != _sha256_bytes(
        _canonical([record["row_id"] for record in records])
    ):
        raise BFCLConfirmationSourceError("source index row-ID digest differs")
    aggregates = value["aggregates"]
    expected_source_counts = dict(policy.expected_source_rows)
    expected_selected_counts = {
        category: len(category_records[category]) for category in policy.category_order
    }
    expected_aggregates = {
        "selected_category_counts": expected_selected_counts,
        "selected_direct_rows": policy.expected_selected_direct_rows,
        "selected_rows": policy.expected_selected_rows,
        "selected_tool_rows": policy.expected_selected_tool_rows,
        "source_category_counts": expected_source_counts,
        "source_rows": policy.total_source_rows,
    }
    if _canonical(aggregates) != _canonical(expected_aggregates):
        raise BFCLConfirmationSourceError("source index aggregates differ")
    if type(value["source_files"]) is not dict or set(value["source_files"]) != set(
        policy.remote_files
    ):
        raise BFCLConfirmationSourceError("source index file inventory differs")


def _marker_reference(snapshot: FileSnapshot, marker: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **_snapshot_value(snapshot),
        "semantic_sha256": marker["semantic_sha256"],
        "status": marker["status"],
    }


def build_report(
    *, index: Mapping[str, Any], index_snapshot: FileSnapshot,
    marker_reference: Mapping[str, Any], context: SourceContext,
) -> dict[str, Any]:
    return _with_semantic({
        "aggregates": index["aggregates"],
        "artifact_namespace": contract.ARTIFACT_NAMESPACE,
        "boundaries": index["boundaries"],
        "contract": {
            "file_sha256": context.contract_file_sha256,
            "relative_path": contract.CONTRACT_RELATIVE_PATH,
        },
        "dataset": index["dataset"],
        "execution": dict(context.execution),
        "index": {
            **_snapshot_value(index_snapshot),
            "semantic_sha256": index["semantic_sha256"],
        },
        "marker": dict(marker_reference),
        "records_sha256": index["records_sha256"],
        "report_version": 1,
        "row_ids_sha256": index["row_ids_sha256"],
        "scope": REPORT_SCOPE,
        "source_file_count": len(index["source_files"]),
        "source_files_sha256": _sha256_bytes(_canonical(index["source_files"])),
        "status": "complete",
    })


def _scan_raw(value: Any) -> None:
    if type(value) is dict:
        for key, item in value.items():
            if key in FORBIDDEN_TRACKED_KEYS:
                raise BFCLConfirmationSourceError(f"raw tracked key rejected: {key}")
            _scan_raw(item)
    elif type(value) is list:
        for item in value:
            _scan_raw(item)


def _validate_file_reference(
    value: Any, *, label: str, semantic: bool = False, git_blob: bool = False
) -> None:
    expected = {"file_sha256", "relative_path", "size_bytes"}
    if semantic:
        expected.add("semantic_sha256")
    if git_blob:
        expected.add("git_blob_sha1")
    if type(value) is not dict or set(value) != expected:
        raise BFCLConfirmationSourceError(f"{label} reference schema differs")
    relative_path = value["relative_path"]
    parsed = PurePosixPath(relative_path) if type(relative_path) is str else None
    if (
        parsed is None
        or not relative_path
        or parsed.is_absolute()
        or "." in parsed.parts
        or ".." in parsed.parts
        or not _is_hex(value["file_sha256"], 64)
        or type(value["size_bytes"]) is not int
        or value["size_bytes"] <= 0
        or (semantic and not _is_hex(value["semantic_sha256"], 64))
        or (git_blob and not _is_hex(value["git_blob_sha1"], 40))
    ):
        raise BFCLConfirmationSourceError(f"{label} reference value differs")


def _validate_execution_structure(value: Any) -> None:
    expected = {
        "contract_commit", "execution_commit", "execution_files",
        "execution_files_sha256", "execution_tree", "worktree_clean_before_attempt",
    }
    if type(value) is not dict or set(value) != expected:
        raise BFCLConfirmationSourceError("execution schema differs")
    if (
        value["contract_commit"] != EXPECTED_CONTRACT_COMMIT
        or not _is_hex(value["execution_commit"], 40)
        or not _is_hex(value["execution_tree"], 40)
        or not _is_hex(value["execution_files_sha256"], 64)
        or value["worktree_clean_before_attempt"] is not True
        or type(value["execution_files"]) is not dict
        or value["execution_files_sha256"]
        != _sha256_bytes(_canonical(value["execution_files"]))
    ):
        raise BFCLConfirmationSourceError("execution value differs")
    if value["execution_files"] and set(value["execution_files"]) != set(
        IMPLEMENTATION_RELATIVE_PATHS
    ):
        raise BFCLConfirmationSourceError("execution file inventory differs")
    for relative_path, reference in value["execution_files"].items():
        _validate_file_reference(reference, label="execution file")
        if reference["relative_path"] != relative_path:
            raise BFCLConfirmationSourceError("execution file path binding differs")


def _expected_aggregates(policy: SourcePolicy) -> dict[str, Any]:
    return {
        "selected_category_counts": {
            category: (
                policy.expected_selected_direct_rows
                if category == policy.direct_category
                else policy.positive_rows_per_category
            )
            for category in policy.category_order
        },
        "selected_direct_rows": policy.expected_selected_direct_rows,
        "selected_rows": policy.expected_selected_rows,
        "selected_tool_rows": policy.expected_selected_tool_rows,
        "source_category_counts": dict(policy.expected_source_rows),
        "source_rows": policy.total_source_rows,
    }


def validate_report(value: Mapping[str, Any], *, policy: SourcePolicy) -> None:
    _validate_policy(policy)
    expected_keys = {
        "aggregates", "artifact_namespace", "boundaries", "contract", "dataset",
        "execution", "index", "marker", "records_sha256", "report_version",
        "row_ids_sha256", "scope", "semantic_sha256", "source_file_count",
        "source_files_sha256", "status",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise BFCLConfirmationSourceError("source report schema differs")
    if value["semantic_sha256"] != _semantic(value):
        raise BFCLConfirmationSourceError("source report semantic hash differs")
    if (
        value["artifact_namespace"] != contract.ARTIFACT_NAMESPACE
        or value["scope"] != REPORT_SCOPE
        or value["status"] != "complete"
        or type(value["report_version"]) is not int
        or value["report_version"] != 1
        or type(value["source_file_count"]) is not int
        or value["source_file_count"] != len(policy.remote_files)
        or not _is_hex(value["records_sha256"], 64)
        or not _is_hex(value["row_ids_sha256"], 64)
        or not _is_hex(value["source_files_sha256"], 64)
    ):
        raise BFCLConfirmationSourceError("source report identity differs")
    expected_boundaries = {
        "content_values_used_for_selection": False,
        "failure_aware_policy_selected": False,
        "model_prompt_probe_or_metric_executed": False,
        "prior_exposed_row_selected": False,
        "tool_or_final_answer_evaluated": False,
    }
    expected_contract = {
        "file_sha256": EXPECTED_CONTRACT_SHA256,
        "relative_path": contract.CONTRACT_RELATIVE_PATH,
    }
    expected_dataset = {
        "repository": contract.SOURCE_REPOSITORY,
        "revision": policy.source_revision,
    }
    if (
        _canonical(value["aggregates"]) != _canonical(_expected_aggregates(policy))
        or _canonical(value["boundaries"]) != _canonical(expected_boundaries)
        or _canonical(value["contract"]) != _canonical(expected_contract)
        or _canonical(value["dataset"]) != _canonical(expected_dataset)
    ):
        raise BFCLConfirmationSourceError("source report fixed fields differ")
    _validate_execution_structure(value["execution"])
    _validate_file_reference(value["index"], label="source index", semantic=True)
    marker = value["marker"]
    marker_keys = {
        "file_sha256", "relative_path", "semantic_sha256", "size_bytes", "status",
    }
    if type(marker) is not dict or set(marker) != marker_keys:
        raise BFCLConfirmationSourceError("source marker reference schema differs")
    marker_file = {key: marker[key] for key in marker_keys - {"status"}}
    _validate_file_reference(marker_file, label="source marker", semantic=True)
    if marker["status"] != MARKER_STATUS or not marker["relative_path"].endswith(
        f"/{MARKER_NAME}"
    ):
        raise BFCLConfirmationSourceError("source marker reference value differs")
    _scan_raw(value)


def build_manifest(
    *, report: Mapping[str, Any], report_snapshot: FileSnapshot
) -> dict[str, Any]:
    value = _with_semantic({
        "aggregates": report["aggregates"],
        "artifact_namespace": contract.ARTIFACT_NAMESPACE,
        "boundaries": report["boundaries"],
        "contract": report["contract"],
        "dataset": report["dataset"],
        "execution": report["execution"],
        "manifest_version": 1,
        "marker": report["marker"],
        "records_sha256": report["records_sha256"],
        "row_ids_sha256": report["row_ids_sha256"],
        "scope": MANIFEST_SCOPE,
        "source_file_count": report["source_file_count"],
        "source_files_sha256": report["source_files_sha256"],
        "status": "recorded",
        "terminal_report": {
            **_snapshot_value(report_snapshot),
            "semantic_sha256": report["semantic_sha256"],
        },
    })
    validate_manifest(value, source_file_count=report["source_file_count"])
    return value


def validate_manifest(value: Mapping[str, Any], *, source_file_count: int) -> None:
    expected_keys = {
        "aggregates", "artifact_namespace", "boundaries", "contract", "dataset",
        "execution", "manifest_version", "marker", "records_sha256",
        "row_ids_sha256", "scope", "semantic_sha256", "source_file_count",
        "source_files_sha256", "status", "terminal_report",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise BFCLConfirmationSourceError("tracked manifest schema differs")
    if value["semantic_sha256"] != _semantic(value):
        raise BFCLConfirmationSourceError("tracked manifest semantic hash differs")
    if (
        type(source_file_count) is not int
        or source_file_count <= 0
        or value["artifact_namespace"] != contract.ARTIFACT_NAMESPACE
        or value["scope"] != MANIFEST_SCOPE
        or value["status"] != "recorded"
        or type(value["manifest_version"]) is not int
        or value["manifest_version"] != 1
        or type(value["source_file_count"]) is not int
        or value["source_file_count"] != source_file_count
    ):
        raise BFCLConfirmationSourceError("tracked manifest identity differs")
    expected_boundaries = {
        "content_values_used_for_selection": False,
        "failure_aware_policy_selected": False,
        "model_prompt_probe_or_metric_executed": False,
        "prior_exposed_row_selected": False,
        "tool_or_final_answer_evaluated": False,
    }
    expected_contract = {
        "file_sha256": EXPECTED_CONTRACT_SHA256,
        "relative_path": contract.CONTRACT_RELATIVE_PATH,
    }
    dataset = value["dataset"]
    if (
        _canonical(value["boundaries"]) != _canonical(expected_boundaries)
        or _canonical(value["contract"]) != _canonical(expected_contract)
        or type(dataset) is not dict
        or set(dataset) != {"repository", "revision"}
        or dataset["repository"] != contract.SOURCE_REPOSITORY
        or not _is_hex(dataset["revision"], 40)
        or not _is_hex(value["records_sha256"], 64)
        or not _is_hex(value["row_ids_sha256"], 64)
        or not _is_hex(value["source_files_sha256"], 64)
    ):
        raise BFCLConfirmationSourceError("tracked manifest fixed fields differ")
    aggregates = value["aggregates"]
    aggregate_keys = {
        "selected_category_counts", "selected_direct_rows", "selected_rows",
        "selected_tool_rows", "source_category_counts", "source_rows",
    }
    if type(aggregates) is not dict or set(aggregates) != aggregate_keys:
        raise BFCLConfirmationSourceError("tracked manifest aggregate schema differs")
    scalar_keys = {
        "selected_direct_rows", "selected_rows", "selected_tool_rows", "source_rows"
    }
    if any(type(aggregates[key]) is not int or aggregates[key] < 0 for key in scalar_keys):
        raise BFCLConfirmationSourceError("tracked manifest aggregate types differ")
    for key in ("selected_category_counts", "source_category_counts"):
        mapping = aggregates[key]
        if (
            type(mapping) is not dict
            or not mapping
            or any(type(name) is not str or not name for name in mapping)
            or any(type(count) is not int or count < 0 for count in mapping.values())
        ):
            raise BFCLConfirmationSourceError("tracked manifest category counts differ")
    if (
        aggregates["selected_rows"]
        != aggregates["selected_direct_rows"] + aggregates["selected_tool_rows"]
        or aggregates["selected_rows"]
        != sum(aggregates["selected_category_counts"].values())
        or aggregates["source_rows"]
        != sum(aggregates["source_category_counts"].values())
    ):
        raise BFCLConfirmationSourceError("tracked manifest count algebra differs")
    _validate_execution_structure(value["execution"])
    marker = value["marker"]
    if type(marker) is not dict or set(marker) != {
        "file_sha256", "relative_path", "semantic_sha256", "size_bytes", "status"
    }:
        raise BFCLConfirmationSourceError("tracked marker schema differs")
    _validate_file_reference(
        {key: item for key, item in marker.items() if key != "status"},
        label="tracked marker",
        semantic=True,
    )
    if marker["status"] != MARKER_STATUS:
        raise BFCLConfirmationSourceError("tracked marker status differs")
    _validate_file_reference(
        value["terminal_report"], label="terminal report", semantic=True
    )
    _scan_raw(value)


def _verify_raw_inventory(paths: SourcePaths, policy: SourcePolicy) -> None:
    if paths.raw_directory.is_symlink() or not paths.raw_directory.is_dir():
        raise BFCLConfirmationSourceError("raw source directory differs")
    expected_files = set(policy.remote_files)
    observed_files: set[str] = set()
    for item in paths.raw_directory.rglob("*"):
        _assert_no_symlink(item, root=paths.project_root, allow_missing=False)
        if item.is_dir():
            continue
        if not item.is_file():
            raise BFCLConfirmationSourceError("raw source contains a special file")
        observed_files.add(item.relative_to(paths.raw_directory).as_posix())
    if observed_files != expected_files:
        raise BFCLConfirmationSourceError("raw source inventory differs")


def _source_payloads_and_snapshots(
    paths: SourcePaths, policy: SourcePolicy
) -> tuple[dict[str, bytes], dict[str, FileSnapshot]]:
    _verify_raw_inventory(paths, policy)
    payloads: dict[str, bytes] = {}
    snapshots: dict[str, FileSnapshot] = {}
    for relative_path, expected in policy.remote_files.items():
        path = paths.raw_file(relative_path)
        snapshot = _snapshot(path, root=paths.project_root, git_blob=True)
        if (
            snapshot.size_bytes != expected["size_bytes"]
            or snapshot.git_blob_sha1 != expected["git_blob_sha1"]
        ):
            raise BFCLConfirmationSourceError("persisted source blob differs")
        payloads[relative_path] = path.read_bytes()
        snapshots[relative_path] = snapshot
    return payloads, snapshots


def _source_snapshots(
    paths: SourcePaths, policy: SourcePolicy
) -> dict[str, FileSnapshot]:
    _verify_raw_inventory(paths, policy)
    snapshots = {}
    for relative_path, expected in policy.remote_files.items():
        snapshot = _snapshot(
            paths.raw_file(relative_path), root=paths.project_root, git_blob=True
        )
        if (
            snapshot.size_bytes != expected["size_bytes"]
            or snapshot.git_blob_sha1 != expected["git_blob_sha1"]
        ):
            raise BFCLConfirmationSourceError("persisted source blob differs")
        snapshots[relative_path] = snapshot
    return snapshots


def verify_final_structural(
    paths: SourcePaths, policy: SourcePolicy
) -> tuple[dict[str, Any], dict[str, Any]]:
    if paths.final_directory.is_symlink() or not paths.final_directory.is_dir():
        raise BFCLConfirmationSourceError("final source directory differs")
    if {item.name for item in paths.final_directory.iterdir()} != {INDEX_NAME, REPORT_NAME}:
        raise BFCLConfirmationSourceError("final source inventory differs")
    index = _load_pretty_json(paths.final_index, "source index")
    report = _load_pretty_json(paths.final_report, "source report")
    validate_index(index, policy=policy)
    validate_report(report, policy=policy)
    if (
        report["marker"]["relative_path"]
        != _relative(paths.attempt_marker, paths.project_root)
        or report["index"]["relative_path"]
        != _relative(paths.final_index, paths.project_root)
    ):
        raise BFCLConfirmationSourceError("source report artifact paths differ")
    snapshots = _source_snapshots(paths, policy)
    if index["source_files"] != {
        key: _source_reference(key, snapshots[key]) for key in sorted(snapshots)
    }:
        raise BFCLConfirmationSourceError("index source linkage differs")
    index_snapshot = _snapshot(paths.final_index, root=paths.project_root, git_blob=False)
    context = SourceContext(
        contract_file_sha256=report["contract"]["file_sha256"],
        execution=report["execution"],
        policy=policy,
        _authorization=None,
    )
    expected_report = build_report(
        index=index,
        index_snapshot=index_snapshot,
        marker_reference=report["marker"],
        context=context,
    )
    if _canonical(report) != _canonical(expected_report):
        raise BFCLConfirmationSourceError("source report linkage differs")
    return index, report


def verify_final(
    paths: SourcePaths, policy: SourcePolicy
) -> tuple[dict[str, Any], dict[str, Any]]:
    index, report = verify_final_structural(paths, policy)
    payloads, snapshots = _source_payloads_and_snapshots(paths, policy)
    rebuilt = _fatal_warning(
        "persisted BFCL JSONL parse and index",
        lambda: build_index(payloads=payloads, snapshots=snapshots, policy=policy),
    )
    if _canonical(index) != _canonical(rebuilt):
        raise BFCLConfirmationSourceError("source index does not match raw source")
    return index, report


def verify_manifest(paths: SourcePaths, policy: SourcePolicy) -> dict[str, Any]:
    _, report = verify_final(paths, policy)
    manifest = _load_pretty_json(paths.tracked_manifest, "source manifest")
    validate_manifest(manifest, source_file_count=len(policy.remote_files))
    report_snapshot = _snapshot(paths.final_report, root=paths.project_root, git_blob=False)
    expected = build_manifest(report=report, report_snapshot=report_snapshot)
    if _canonical(manifest) != _canonical(expected):
        raise BFCLConfirmationSourceError("source manifest linkage differs")
    if manifest["terminal_report"]["relative_path"] != _relative(
        paths.final_report, paths.project_root
    ):
        raise BFCLConfirmationSourceError("source manifest report path differs")
    return manifest


def _manifest_orphans(paths: SourcePaths) -> list[Path]:
    parent = paths.tracked_manifest.parent
    return [] if not parent.exists() else sorted(
        parent.glob(f".{paths.tracked_manifest.name}.*.candidate")
    )


def inspect_state(
    paths: SourcePaths, policy: SourcePolicy, *, verify_artifacts: bool = True
) -> ResumeDecision:
    _validate_policy(policy)
    for path in (
        paths.raw_directory,
        paths.candidate_directory,
        paths.final_directory,
        paths.tracked_manifest,
    ):
        _assert_no_symlink(path, root=paths.project_root, allow_missing=True)
    if _manifest_orphans(paths):
        raise BFCLConfirmationSourceError("manifest orphan requires inspection")
    candidate = paths.candidate_directory.exists() or paths.candidate_directory.is_symlink()
    final = paths.final_directory.exists() or paths.final_directory.is_symlink()
    manifest = paths.tracked_manifest.exists() or paths.tracked_manifest.is_symlink()
    raw = paths.raw_directory.exists() or paths.raw_directory.is_symlink()
    if candidate:
        raise BFCLConfirmationSourceError("source candidate is terminal and blocks retry")
    if final:
        if not raw:
            raise BFCLConfirmationSourceError("final source exists without raw blobs")
        _verify_raw_inventory(paths, policy)
        if paths.final_directory.is_symlink() or not paths.final_directory.is_dir():
            raise BFCLConfirmationSourceError("final source directory differs")
        if {item.name for item in paths.final_directory.iterdir()} != {
            INDEX_NAME, REPORT_NAME
        }:
            raise BFCLConfirmationSourceError("final source inventory differs")
        if verify_artifacts:
            verify_final(paths, policy)
        if manifest:
            if paths.tracked_manifest.is_symlink() or not paths.tracked_manifest.is_file():
                raise BFCLConfirmationSourceError("tracked source manifest differs")
            if verify_artifacts:
                verify_manifest(paths, policy)
            return ResumeDecision("skip", "source and manifest are complete")
        return ResumeDecision("finalize_manifest", "final source is complete")
    if manifest:
        raise BFCLConfirmationSourceError("manifest exists without final source")
    if raw:
        raise BFCLConfirmationSourceError("raw source exists without durable result")
    return ResumeDecision("start", "source state is absent")


class _RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        raise BFCLConfirmationSourceError("unexpected source redirect")


def _download(relative_path: str, expected: Mapping[str, Any]) -> bytes:
    url = contract.SOURCE_RAW_BASE + relative_path
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname != "huggingface.co":
        raise BFCLConfirmationSourceError("source URL escaped fixed transport")
    request = Request(url, headers={"User-Agent": "agent-research-phase11-bfcl-source-v1"})
    with build_opener(_RejectRedirect()).open(request, timeout=120) as response:
        final_url = response.geturl()
        headers = response.headers
        if final_url != url:
            raise BFCLConfirmationSourceError("source response URL differs")
        if headers.get("X-Repo-Commit") != contract.SOURCE_REVISION:
            raise BFCLConfirmationSourceError("source response revision differs")
        if headers.get("ETag", "").strip('"') != expected["git_blob_sha1"]:
            raise BFCLConfirmationSourceError("source response ETag differs")
        payload = response.read(int(expected["size_bytes"]) + 1)
    return payload


def _fatal_warning(label: str, operation: Callable[[], Any]) -> Any:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return operation()
    except Warning as warning:
        raise BFCLConfirmationSourceError(
            f"{label} emitted fatal {type(warning).__qualname__}: {warning}"
        ) from warning


def _begin_attempt(
    paths: SourcePaths, context: SourceContext
) -> tuple[dict[str, Any], FileSnapshot]:
    paths.candidate_directory.parent.mkdir(parents=True, exist_ok=True)
    _mkdir(paths.candidate_directory, root=paths.project_root)
    marker = _build_marker(context)
    _write_exclusive(paths.attempt_marker, _pretty(marker), root=paths.project_root)
    return marker, _snapshot(paths.attempt_marker, root=paths.project_root, git_blob=False)


def _require_marker_unchanged(
    paths: SourcePaths, context: SourceContext, expected_snapshot: FileSnapshot
) -> None:
    persisted = _load_pretty_json(paths.attempt_marker, "attempt marker")
    _validate_marker(persisted, context)
    if _snapshot(
        paths.attempt_marker, root=paths.project_root, git_blob=False
    ) != expected_snapshot:
        raise BFCLConfirmationSourceError("attempt marker bytes changed")


def _download_all(
    *, paths: SourcePaths, policy: SourcePolicy,
    fetcher: Callable[[str, Mapping[str, Any]], bytes],
) -> tuple[dict[str, bytes], dict[str, FileSnapshot]]:
    paths.raw_directory.parent.mkdir(parents=True, exist_ok=True)
    _mkdir(paths.raw_directory, root=paths.project_root)
    payloads: dict[str, bytes] = {}
    snapshots: dict[str, FileSnapshot] = {}
    for relative_path, expected in sorted(policy.remote_files.items()):
        payload = _fatal_warning(
            f"source download {relative_path}",
            lambda p=relative_path, e=expected: fetcher(p, e),
        )
        if type(payload) is not bytes:
            raise BFCLConfirmationSourceError("source fetcher returned non-bytes")
        if (
            len(payload) != expected["size_bytes"]
            or _git_blob_sha1(payload) != expected["git_blob_sha1"]
        ):
            raise BFCLConfirmationSourceError("downloaded source identity differs")
        target = paths.raw_file(relative_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        _assert_no_symlink(target.parent, root=paths.project_root, allow_missing=False)
        _write_exclusive(target, payload, root=paths.project_root)
        payloads[relative_path] = payload
        snapshots[relative_path] = _snapshot(
            target, root=paths.project_root, git_blob=True
        )
    return payloads, snapshots


def _verify_candidate(
    *, paths: SourcePaths, context: SourceContext, marker: Mapping[str, Any],
    marker_snapshot: FileSnapshot,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if {item.name for item in paths.candidate_directory.iterdir()} != {
        MARKER_NAME, INDEX_NAME, REPORT_NAME
    }:
        raise BFCLConfirmationSourceError("candidate inventory differs")
    index = _load_pretty_json(paths.candidate_index, "candidate index")
    report = _load_pretty_json(paths.candidate_report, "candidate report")
    validate_index(index, policy=context.policy)
    validate_report(report, policy=context.policy)
    payloads, snapshots = _source_payloads_and_snapshots(paths, context.policy)
    rebuilt = _fatal_warning(
        "candidate BFCL JSONL parse and index",
        lambda: build_index(
            payloads=payloads, snapshots=snapshots, policy=context.policy
        ),
    )
    if _canonical(index) != _canonical(rebuilt):
        raise BFCLConfirmationSourceError("candidate index differs from raw source")
    candidate_snapshot = _snapshot(
        paths.candidate_index, root=paths.project_root, git_blob=False
    )
    final_snapshot = FileSnapshot(
        relative_path=_relative(paths.final_index, paths.project_root),
        file_sha256=candidate_snapshot.file_sha256,
        git_blob_sha1=None,
        size_bytes=candidate_snapshot.size_bytes,
    )
    expected_report = build_report(
        index=index,
        index_snapshot=final_snapshot,
        marker_reference=_marker_reference(marker_snapshot, marker),
        context=context,
    )
    if _canonical(report) != _canonical(expected_report):
        raise BFCLConfirmationSourceError("candidate report linkage differs")
    _require_marker_unchanged(paths, context, marker_snapshot)
    return index, report


def _run_start(
    *, paths: SourcePaths, context: SourceContext,
    fetcher: Callable[[str, Mapping[str, Any]], bytes],
    assert_unchanged: Callable[[], None],
    before_body_access: Callable[[], None] | None,
) -> TransactionSummary:
    marker, marker_snapshot = _begin_attempt(paths, context)
    if before_body_access is not None:
        before_body_access()
    _require_marker_unchanged(paths, context, marker_snapshot)
    payloads, snapshots = _download_all(
        paths=paths, policy=context.policy, fetcher=fetcher
    )
    assert_unchanged()
    index = _fatal_warning(
        "BFCL JSONL parse and content-blind selection",
        lambda: build_index(
            payloads=payloads, snapshots=snapshots, policy=context.policy
        ),
    )
    _write_exclusive(paths.candidate_index, _pretty(index), root=paths.project_root)
    candidate_index_snapshot = _snapshot(
        paths.candidate_index, root=paths.project_root, git_blob=False
    )
    final_index_snapshot = FileSnapshot(
        relative_path=_relative(paths.final_index, paths.project_root),
        file_sha256=candidate_index_snapshot.file_sha256,
        git_blob_sha1=None,
        size_bytes=candidate_index_snapshot.size_bytes,
    )
    report = build_report(
        index=index,
        index_snapshot=final_index_snapshot,
        marker_reference=_marker_reference(marker_snapshot, marker),
        context=context,
    )
    _write_exclusive(paths.candidate_report, _pretty(report), root=paths.project_root)
    _, verified_report = _verify_candidate(
        paths=paths,
        context=context,
        marker=marker,
        marker_snapshot=marker_snapshot,
    )
    assert_unchanged()
    paths.attempt_marker.unlink()
    _fsync_directory(paths.candidate_directory)
    _rename_directory_no_replace(paths.candidate_directory, paths.final_directory)
    _fsync_directory(paths.final_directory.parent)
    report_snapshot = _snapshot(
        paths.final_report, root=paths.project_root, git_blob=False
    )
    manifest = build_manifest(
        report=verified_report, report_snapshot=report_snapshot
    )
    paths.tracked_manifest.parent.mkdir(parents=True, exist_ok=True)
    _write_no_clobber(paths.tracked_manifest, _pretty(manifest), root=paths.project_root)
    persisted = _load_pretty_json(paths.tracked_manifest, "source manifest")
    validate_manifest(persisted, source_file_count=len(context.policy.remote_files))
    if _canonical(persisted) != _canonical(manifest):
        raise BFCLConfirmationSourceError("persisted manifest differs")
    return _summary(
        action="run",
        policy=context.policy,
        manifest_path=paths.tracked_manifest,
        manifest=persisted,
        network=True,
        row_values_read=True,
    )


def _summary(
    *, action: str, policy: SourcePolicy, manifest_path: Path,
    manifest: Mapping[str, Any], network: bool, row_values_read: bool,
) -> TransactionSummary:
    aggregates = manifest["aggregates"]
    return TransactionSummary(
        action=action,
        source_bytes_read=True,
        task_row_values_read=row_values_read,
        network_performed=network,
        source_rows=aggregates["source_rows"],
        selected_rows=aggregates["selected_rows"],
        selected_direct_rows=aggregates["selected_direct_rows"],
        selected_tool_rows=aggregates["selected_tool_rows"],
        manifest_file_sha256=_sha256_file(manifest_path),
        manifest_semantic_sha256=manifest["semantic_sha256"],
    )


def _finalize_manifest(paths: SourcePaths, policy: SourcePolicy) -> TransactionSummary:
    _, report = verify_final_structural(paths, policy)
    report_snapshot = _snapshot(paths.final_report, root=paths.project_root, git_blob=False)
    manifest = build_manifest(report=report, report_snapshot=report_snapshot)
    paths.tracked_manifest.parent.mkdir(parents=True, exist_ok=True)
    _write_no_clobber(paths.tracked_manifest, _pretty(manifest), root=paths.project_root)
    verified = _load_pretty_json(paths.tracked_manifest, "source manifest")
    validate_manifest(verified, source_file_count=len(policy.remote_files))
    if _canonical(verified) != _canonical(manifest):
        raise BFCLConfirmationSourceError("persisted manifest differs")
    return _summary(
        action="finalize_manifest",
        policy=policy,
        manifest_path=paths.tracked_manifest,
        manifest=verified,
        network=False,
        row_values_read=False,
    )


def _skip(paths: SourcePaths, policy: SourcePolicy) -> TransactionSummary:
    verified = verify_manifest(paths, policy)
    return _summary(
        action="skip",
        policy=policy,
        manifest_path=paths.tracked_manifest,
        manifest=verified,
        network=False,
        row_values_read=True,
    )


def _synthetic_context(policy: SourcePolicy) -> SourceContext:
    execution_files: dict[str, Any] = {}
    execution = {
        "contract_commit": EXPECTED_CONTRACT_COMMIT,
        "execution_commit": "2" * 40,
        "execution_files": execution_files,
        "execution_files_sha256": _sha256_bytes(_canonical(execution_files)),
        "execution_tree": "3" * 40,
        "worktree_clean_before_attempt": True,
    }
    return SourceContext(EXPECTED_CONTRACT_SHA256, execution, policy, object())


def run_synthetic_transaction(
    *, paths: SourcePaths, policy: SourcePolicy,
    fetcher: Callable[[str, Mapping[str, Any]], bytes],
    before_body_access: Callable[[], None] | None = None,
) -> TransactionSummary:
    project = PROJECT_ROOT.resolve()
    if (
        paths.project_root == project
        or paths.project_root in project.parents
        or project in paths.project_root.parents
    ):
        raise BFCLConfirmationSourceError(
            "synthetic transaction overlaps production namespace"
        )
    production = SourcePolicy.production()
    if (
        policy.total_source_rows >= production.total_source_rows
        or policy.expected_selected_rows >= production.expected_selected_rows
    ):
        raise BFCLConfirmationSourceError(
            "synthetic transaction cannot use production-sized population"
        )
    if set(policy.remote_files) & set(contract.REMOTE_SOURCE_FILES):
        raise BFCLConfirmationSourceError(
            "synthetic transaction cannot access a production source path"
        )
    decision = inspect_state(paths, policy, verify_artifacts=False)
    context = _synthetic_context(policy)
    if decision.action == "start":
        return _run_start(
            paths=paths,
            context=context,
            fetcher=fetcher,
            assert_unchanged=lambda: None,
            before_body_access=before_body_access,
        )
    if decision.action == "finalize_manifest":
        return _finalize_manifest(paths, policy)
    return _skip(paths, policy)


def run_production_transaction(context: SourceContext) -> TransactionSummary:
    if type(context._authorization) is not _ProductionAuthorization:
        raise BFCLConfirmationSourceError("production source context is unauthorized")
    assert_production_context_unchanged(context, require_clean=True)
    paths = SourcePaths.production()
    decision = inspect_state(paths, context.policy, verify_artifacts=False)
    if decision.action == "start":
        return _run_start(
            paths=paths,
            context=context,
            fetcher=_download,
            assert_unchanged=lambda: assert_production_context_unchanged(
                context, require_clean=True
            ),
            before_body_access=None,
        )
    if decision.action == "finalize_manifest":
        _, report = verify_final_structural(paths, context.policy)
        _validate_stored_execution(report["execution"])
        return _finalize_manifest(paths, context.policy)
    summary = _skip(paths, context.policy)
    manifest = _load_pretty_json(paths.tracked_manifest, "source manifest")
    _validate_stored_execution(manifest["execution"])
    return summary


def verify_production_artifacts() -> TransactionSummary:
    _require_clean(PROJECT_ROOT)
    contract.load_and_validate_contract(PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH)
    if _sha256_file(PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH) != EXPECTED_CONTRACT_SHA256:
        raise BFCLConfirmationSourceError("BFCL source contract hash differs")
    paths = SourcePaths.production()
    manifest = verify_manifest(paths, SourcePolicy.production())
    _validate_stored_execution(manifest["execution"])
    return _summary(
        action="verified",
        policy=SourcePolicy.production(),
        manifest_path=paths.tracked_manifest,
        manifest=manifest,
        network=False,
        row_values_read=True,
    )
