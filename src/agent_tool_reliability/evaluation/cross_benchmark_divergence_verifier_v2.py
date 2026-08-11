"""Correctly verify the preserved cross-benchmark divergence result.

The v1 analysis result is immutable.  This module implements the single
preregistered correction from the v2 contract: a stored JSON mapping is
validated by its exact key set and per-key SHA-256 values, not by mapping
iteration order.  No analysis formula, source aggregate, renderer, or result
byte is changed here.
"""

from __future__ import annotations

from copy import deepcopy
import ctypes
from dataclasses import dataclass
import errno
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from typing import Any, Callable, Mapping

from agent_tool_reliability.evaluation import (
    cross_benchmark_divergence_failure as failure,
)
from agent_tool_reliability.evaluation import (
    cross_benchmark_divergence_verifier_contract_v2 as contract,
)
from agent_tool_reliability.evaluation import unified_eval_harness as common


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_COMMIT = "2e1ae98a3c35ca85b7db01fcdf3f5eeec22c46d7"
CONTRACT_TREE = "48f0b42e14ec0f9216cd6e1e7ffe73a66e886857"
CONTRACT_FILE_SHA256 = (
    "520c001af812d7349b2e85fc8f8c346504070869b0fac7e48cdb15d67260f234"
)
CONTRACT_SEMANTIC_SHA256 = (
    "dc42ad8955095cca35a99c8f073f9108f99a049ee6c9da439fec8ca3de6be160"
)
CONTRACT_SIZE_BYTES = 8_536

RUNNER_RELATIVE_PATHS = contract.PLANNED_RUNNER_RELATIVE_PATHS
RESULT_JSON_RELATIVE_PATH = failure.RESULT_JSON_RELATIVE_PATH
RESULT_MARKDOWN_RELATIVE_PATH = failure.RESULT_MARKDOWN_RELATIVE_PATH
EVIDENCE_RELATIVE_PATH = contract.FUTURE_EVIDENCE_RELATIVE_PATH
CANDIDATE_RELATIVE_PATH = contract.VERIFICATION_CANDIDATE_RELATIVE_PATH
FINAL_RELATIVE_PATH = contract.VERIFICATION_FINAL_RELATIVE_PATH
REPORT_LEAF = contract.VERIFICATION_REPORT_LEAF
ATTEMPT_LEAF = "attempt.v2.json"

MARKER_SCOPE = (
    "phase11-cross-benchmark-divergence-verifier-correction-v2-attempt"
)
REPORT_SCOPE = (
    "phase11-cross-benchmark-divergence-verifier-correction-v2-local-report"
)
EVIDENCE_SCOPE = (
    "phase11-cross-benchmark-divergence-verifier-correction-v2-evidence"
)

_HEX = frozenset("0123456789abcdef")
_FORBIDDEN_KEYS = {
    *contract._FORBIDDEN_KEYS,
    "analysis",
    "benchmarks",
    "correct_delta",
    "cost_delta",
    "decomposition",
    "overall_contrasts",
    "subgroups",
}


class CrossBenchmarkDivergenceVerifierV2Error(RuntimeError):
    """The correction boundary, fixed result, or verification artifact differs."""


@dataclass(frozen=True, slots=True)
class VerificationPaths:
    root: Path
    candidate: Path
    final: Path
    evidence: Path
    result_json: Path
    result_markdown: Path
    failure_evidence: Path
    correction_contract: Path

    @classmethod
    def production(cls) -> "VerificationPaths":
        return cls(
            root=PROJECT_ROOT,
            candidate=PROJECT_ROOT / CANDIDATE_RELATIVE_PATH,
            final=PROJECT_ROOT / FINAL_RELATIVE_PATH,
            evidence=PROJECT_ROOT / EVIDENCE_RELATIVE_PATH,
            result_json=PROJECT_ROOT / RESULT_JSON_RELATIVE_PATH,
            result_markdown=PROJECT_ROOT / RESULT_MARKDOWN_RELATIVE_PATH,
            failure_evidence=PROJECT_ROOT / contract.FAILURE_EVIDENCE_RELATIVE_PATH,
            correction_contract=PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH,
        )

    @classmethod
    def fixture(cls, root: Path) -> "VerificationPaths":
        return cls(
            root=root,
            candidate=root / "local" / ".verification.candidate",
            final=root / "local" / "verification",
            evidence=root / "manifests" / "verification.json",
            result_json=root / "inputs" / "result.json",
            result_markdown=root / "inputs" / "result.md",
            failure_evidence=root / "inputs" / "failure.json",
            correction_contract=root / "inputs" / "contract.json",
        )


@dataclass(frozen=True, slots=True)
class FileSnapshot:
    inode: int
    mode: int
    modified_time_ns: int
    size_bytes: int
    file_sha256: str


@dataclass(frozen=True, slots=True)
class VerificationContext:
    execution: dict[str, Any]
    fixed_results: dict[str, Any]
    contract_reference: dict[str, Any]
    boundaries: dict[str, Any]
    preserved_snapshots: dict[str, FileSnapshot] | None = None


@dataclass(frozen=True, slots=True)
class ProductionInputSummary:
    contract_file_sha256: str
    contract_semantic_sha256: str
    execution_commit: str
    execution_tree: str
    preserved_result_file_count: int
    resume_action: str
    corrected_replay_performed: bool


@dataclass(frozen=True, slots=True)
class VerificationSummary:
    action: str
    evidence_file_sha256: str
    evidence_semantic_sha256: str
    report_file_sha256: str
    report_semantic_sha256: str
    corrected_replay_performed: bool
    result_claim_accepted: bool


def canonical_json_bytes(value: Any) -> bytes:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            f"verification value is not strict JSON: {error}"
        ) from error


def pretty_json_bytes(value: Mapping[str, Any]) -> bytes:
    try:
        return (
            json.dumps(
                value,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            f"verification value is not strict JSON: {error}"
        ) from error


def semantic_sha256(value: Mapping[str, Any]) -> str:
    payload = {key: child for key, child in value.items() if key != "semantic_sha256"}
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_hex(value: Any, lengths: tuple[int, ...]) -> bool:
    return (
        type(value) is str
        and len(value) in lengths
        and all(character in _HEX for character in value)
    )


def _scan_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise CrossBenchmarkDivergenceVerifierV2Error(
                    f"verification key must be text at {path}"
                )
            if key in _FORBIDDEN_KEYS:
                raise CrossBenchmarkDivergenceVerifierV2Error(
                    f"forbidden verification key at {path}.{key}"
                )
            _scan_raw_free(child, f"{path}.{key}")
    elif type(value) is list:
        if len(value) > 32:
            raise CrossBenchmarkDivergenceVerifierV2Error(
                f"verification array is too large at {path}"
            )
        for index, child in enumerate(value):
            _scan_raw_free(child, f"{path}[{index}]")
    elif value is None or type(value) in {bool, int, str}:
        return
    else:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            f"unsupported verification value at {path}"
        )


def _assert_path(path: Path, root: Path, *, must_exist: bool) -> None:
    if root.is_symlink():
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "verification root cannot be a symlink"
        )
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "verification path escapes root"
        ) from error
    cursor = root.absolute()
    for part in relative.parts:
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if stat.S_ISLNK(os.lstat(cursor).st_mode):
                raise CrossBenchmarkDivergenceVerifierV2Error(
                    "verification path contains symlink"
                )
    if must_exist and not path.exists():
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "required verification path is absent"
        )


def _ensure_directory(path: Path, root: Path) -> None:
    try:
        relative = path.absolute().relative_to(root.absolute())
    except ValueError as error:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "verification directory escapes root"
        ) from error
    if root.is_symlink() or not root.is_dir():
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "verification root is not a real directory"
        )
    cursor = root.absolute()
    for part in relative.parts:
        parent = cursor
        cursor /= part
        if cursor.exists() or cursor.is_symlink():
            if cursor.is_symlink() or not cursor.is_dir():
                raise CrossBenchmarkDivergenceVerifierV2Error(
                    "verification directory component differs"
                )
            continue
        os.mkdir(cursor, 0o755)
        _fsync_directory(parent)


def _require_regular(path: Path, root: Path, label: str) -> None:
    _assert_path(path, root, must_exist=True)
    if not stat.S_ISREG(os.lstat(path).st_mode):
        raise CrossBenchmarkDivergenceVerifierV2Error(
            f"{label} is not a regular file"
        )


def _snapshot_file(path: Path, root: Path, label: str) -> FileSnapshot:
    _require_regular(path, root, label)
    before = os.stat(path, follow_symlinks=False)
    digest = sha256_file(path)
    after = os.stat(path, follow_symlinks=False)
    identity_before = (
        before.st_ino,
        before.st_mode,
        before.st_mtime_ns,
        before.st_size,
    )
    identity_after = (
        after.st_ino,
        after.st_mode,
        after.st_mtime_ns,
        after.st_size,
    )
    if identity_before != identity_after:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            f"{label} changed while hashing"
        )
    return FileSnapshot(
        inode=after.st_ino,
        mode=after.st_mode,
        modified_time_ns=after.st_mtime_ns,
        size_bytes=after.st_size,
        file_sha256=digest,
    )


def _load_json(path: Path, root: Path, label: str) -> dict[str, Any]:
    _require_regular(path, root, label)
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=lambda item: (_ for _ in ()).throw(ValueError(item)),
        )
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as error:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            f"invalid {label}: {error}"
        ) from error
    if type(value) is not dict:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            f"{label} must be an object"
        )
    return value


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _write_exclusive(path: Path, payload: bytes, root: Path) -> None:
    _assert_path(path.parent, root, must_exist=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(descriptor, "wb", closefd=False) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
    finally:
        os.close(descriptor)
    _fsync_directory(path.parent)


def _rename_directory_no_replace(candidate: Path, final: Path) -> None:
    if final.exists() or final.is_symlink():
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "competing final verification directory exists"
        )
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        function = libc.renamex_np
        function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        function.restype = ctypes.c_int
        if function(os.fsencode(candidate), os.fsencode(final), 0x00000004) != 0:
            number = ctypes.get_errno()
            if number == errno.EEXIST or final.exists() or final.is_symlink():
                raise CrossBenchmarkDivergenceVerifierV2Error(
                    "competing final verification directory won race"
                )
            raise CrossBenchmarkDivergenceVerifierV2Error(
                f"exclusive verification rename failed: errno={number}"
            )
    else:  # pragma: no cover - production runtime is fixed to Darwin.
        if final.exists() or final.is_symlink():
            raise CrossBenchmarkDivergenceVerifierV2Error(
                "competing final verification directory exists"
            )
        os.rename(candidate, final)
    _fsync_directory(final.parent)


def _publish_evidence_no_clobber(path: Path, payload: bytes, root: Path) -> None:
    _assert_path(path, root, must_exist=False)
    if path.exists() or path.is_symlink():
        if path.is_file() and not path.is_symlink() and path.read_bytes() == payload:
            return
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "refusing to overwrite verification evidence"
        )
    _ensure_directory(path.parent, root)
    _assert_path(path.parent, root, must_exist=True)
    candidate = path.with_name(f".{path.name}.candidate")
    if candidate.exists() or candidate.is_symlink():
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "orphan verification evidence candidate exists"
        )
    _write_exclusive(candidate, payload, root)
    try:
        os.link(candidate, path, follow_symlinks=False)
    except FileExistsError as error:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "verification evidence publish lost race"
        ) from error
    _fsync_directory(path.parent)
    candidate.unlink()
    _fsync_directory(candidate.parent)


def _git(root: Path, *arguments: str, check: bool = True) -> str:
    completed = subprocess.run(
        ["git", *arguments],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and completed.returncode != 0:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            f"git {' '.join(arguments)} failed"
        )
    return completed.stdout.strip()


def _git_bytes(root: Path, spec: str) -> bytes:
    completed = subprocess.run(
        ["git", "show", spec],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            f"git object is unavailable: {spec}"
        )
    return completed.stdout


def _validate_worktree(
    root: Path,
    *,
    allow_completed_evidence: bool,
) -> None:
    allowed_untracked = {
        RESULT_JSON_RELATIVE_PATH,
        RESULT_MARKDOWN_RELATIVE_PATH,
    }
    if allow_completed_evidence:
        allowed_untracked.add(EVIDENCE_RELATIVE_PATH)
    for line in _git(
        root, "status", "--porcelain=v1", "--untracked-files=all"
    ).splitlines():
        if not line:
            continue
        relative = line[3:]
        if " -> " in relative:
            relative = relative.split(" -> ", 1)[1]
        if not line.startswith("?? ") or relative not in allowed_untracked:
            raise CrossBenchmarkDivergenceVerifierV2Error(
                "clean committed corrected verifier is required"
            )


def _capture_runner_execution(
    root: Path,
    *,
    allow_completed_evidence: bool,
) -> dict[str, Any]:
    if root != PROJECT_ROOT:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "production execution capture requires the fixed project root"
        )
    _validate_worktree(root, allow_completed_evidence=allow_completed_evidence)
    head = _git(root, "rev-parse", "HEAD")
    tree = _git(root, "rev-parse", "HEAD^{tree}")
    if _git(root, "show", "-s", "--format=%T", CONTRACT_COMMIT) != CONTRACT_TREE:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "correction contract commit tree differs"
        )
    ancestry = subprocess.run(
        ["git", "merge-base", "--is-ancestor", CONTRACT_COMMIT, head],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if ancestry.returncode != 0:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "runner commit is not a descendant of correction contract"
        )
    contract_bytes = _git_bytes(root, f"{CONTRACT_COMMIT}:{contract.CONTRACT_RELATIVE_PATH}")
    if hashlib.sha256(contract_bytes).hexdigest() != CONTRACT_FILE_SHA256:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "correction contract commit bytes differ"
        )
    source_files: dict[str, str] = {}
    for relative in RUNNER_RELATIVE_PATHS:
        if subprocess.run(
            ["git", "cat-file", "-e", f"{CONTRACT_COMMIT}:{relative}"],
            cwd=root,
            capture_output=True,
            check=False,
        ).returncode == 0:
            raise CrossBenchmarkDivergenceVerifierV2Error(
                "corrected runner existed at contract commit"
            )
        path = root / relative
        snapshot = _snapshot_file(path, root, relative)
        committed = _git_bytes(root, f"{head}:{relative}")
        if hashlib.sha256(committed).hexdigest() != snapshot.file_sha256:
            raise CrossBenchmarkDivergenceVerifierV2Error(
                "corrected runner differs from execution commit"
            )
        source_files[relative] = snapshot.file_sha256
    return {
        "execution_commit": head,
        "execution_tree": tree,
        "runner_source_files": source_files,
    }


def _validate_runner_execution(
    stored: Mapping[str, Any],
    current: Mapping[str, Any],
    root: Path,
) -> None:
    if type(stored) is not dict or set(stored) != {
        "execution_commit",
        "execution_tree",
        "runner_source_files",
    }:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "corrected runner execution schema differs"
        )
    commit = stored["execution_commit"]
    tree = stored["execution_tree"]
    files = stored["runner_source_files"]
    if (
        not _is_hex(commit, (40, 64))
        or not _is_hex(tree, (40, 64))
        or type(files) is not dict
        or set(files) != set(RUNNER_RELATIVE_PATHS)
        or any(not _is_hex(item, (64,)) for item in files.values())
    ):
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "corrected runner execution value differs"
        )
    if _git(root, "rev-parse", f"{commit}^{{tree}}") != tree:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "corrected runner execution tree differs"
        )
    for relative, expected_hash in files.items():
        if hashlib.sha256(_git_bytes(root, f"{commit}:{relative}")).hexdigest() != expected_hash:
            raise CrossBenchmarkDivergenceVerifierV2Error(
                "stored corrected runner hash differs"
            )
    ancestry = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, current["execution_commit"]],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if ancestry.returncode != 0:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "stored corrected runner commit is not an ancestor"
        )
    if files != current["runner_source_files"]:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "corrected runner source hashes differ"
        )


def validate_corrected_stored_execution(
    stored: Mapping[str, Any],
    current: Mapping[str, Any],
    root: Path,
    *,
    expected_runner_hashes: Mapping[str, str] | None = None,
) -> None:
    """Validate the preserved v1 execution with order-insensitive mapping keys."""

    expected = dict(expected_runner_hashes or contract.ORIGINAL_RUNNER_FILES)
    if type(stored) is not dict or set(stored) != {
        "execution_commit",
        "execution_tree",
        "runner_source_files",
    }:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "preserved result execution schema differs"
        )
    commit = stored["execution_commit"]
    tree = stored["execution_tree"]
    source_files = stored["runner_source_files"]
    if (
        not _is_hex(commit, (40, 64))
        or not _is_hex(tree, (40, 64))
        or type(source_files) is not dict
        or set(source_files) != set(expected)
        or any(not _is_hex(value, (64,)) for value in source_files.values())
    ):
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "preserved result execution value differs"
        )
    for relative, expected_hash in expected.items():
        if source_files.get(relative) != expected_hash:
            raise CrossBenchmarkDivergenceVerifierV2Error(
                "preserved runner per-key hash differs"
            )
    if _git(root, "rev-parse", f"{commit}^{{tree}}") != tree:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "preserved execution tree differs"
        )
    for relative, expected_hash in source_files.items():
        committed = _git_bytes(root, f"{commit}:{relative}")
        if hashlib.sha256(committed).hexdigest() != expected_hash:
            raise CrossBenchmarkDivergenceVerifierV2Error(
                "preserved runner blob hash differs"
            )
    ancestry = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, current["execution_commit"]],
        cwd=root,
        capture_output=True,
        check=False,
    )
    if ancestry.returncode != 0:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "preserved execution commit is not an ancestor"
        )
    current_files = current.get("runner_source_files")
    if type(current_files) is not dict or current_files != expected:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "current original runner source hashes differ"
        )


def _fixed_contract_reference() -> dict[str, Any]:
    return {
        "commit": CONTRACT_COMMIT,
        "file_sha256": CONTRACT_FILE_SHA256,
        "relative_path": contract.CONTRACT_RELATIVE_PATH,
        "semantic_sha256": CONTRACT_SEMANTIC_SHA256,
        "size_bytes": CONTRACT_SIZE_BYTES,
    }


def _fixed_results_reference() -> dict[str, Any]:
    return {
        "failure_evidence": {
            "file_sha256": contract.FAILURE_EVIDENCE_FILE_SHA256,
            "relative_path": contract.FAILURE_EVIDENCE_RELATIVE_PATH,
            "semantic_sha256": contract.FAILURE_EVIDENCE_SEMANTIC_SHA256,
            "size_bytes": 3_542,
        },
        "result_json": {
            **deepcopy(contract.RESULT_FILES[RESULT_JSON_RELATIVE_PATH]),
            "relative_path": RESULT_JSON_RELATIVE_PATH,
            "semantic_sha256": contract.RESULT_SEMANTIC_SHA256,
        },
        "result_markdown": {
            **deepcopy(contract.RESULT_FILES[RESULT_MARKDOWN_RELATIVE_PATH]),
            "relative_path": RESULT_MARKDOWN_RELATIVE_PATH,
        },
    }


def _capture_preserved_snapshots(paths: VerificationPaths) -> dict[str, FileSnapshot]:
    expected = {
        RESULT_JSON_RELATIVE_PATH: contract.RESULT_FILES[RESULT_JSON_RELATIVE_PATH],
        RESULT_MARKDOWN_RELATIVE_PATH: contract.RESULT_FILES[
            RESULT_MARKDOWN_RELATIVE_PATH
        ],
        contract.FAILURE_EVIDENCE_RELATIVE_PATH: {
            "file_sha256": contract.FAILURE_EVIDENCE_FILE_SHA256,
            "size_bytes": 3_542,
        },
    }
    actual_paths = {
        RESULT_JSON_RELATIVE_PATH: paths.result_json,
        RESULT_MARKDOWN_RELATIVE_PATH: paths.result_markdown,
        contract.FAILURE_EVIDENCE_RELATIVE_PATH: paths.failure_evidence,
    }
    snapshots: dict[str, FileSnapshot] = {}
    for relative, reference in expected.items():
        snapshot = _snapshot_file(actual_paths[relative], paths.root, relative)
        if (
            snapshot.file_sha256 != reference["file_sha256"]
            or snapshot.size_bytes != reference["size_bytes"]
        ):
            raise CrossBenchmarkDivergenceVerifierV2Error(
                f"preserved fixed file differs: {relative}"
            )
        snapshots[relative] = snapshot
    return snapshots


def _evidence_candidate(paths: VerificationPaths) -> Path:
    return paths.evidence.with_name(f".{paths.evidence.name}.candidate")


def inspect_output_state(paths: VerificationPaths) -> str:
    for path in (paths.candidate, paths.final, paths.evidence, _evidence_candidate(paths)):
        _assert_path(path, paths.root, must_exist=False)
    if paths.candidate.exists() or paths.candidate.is_symlink():
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "verification candidate requires inspection; retry forbidden"
        )
    evidence_candidate = _evidence_candidate(paths)
    if evidence_candidate.exists() or evidence_candidate.is_symlink():
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "verification evidence candidate requires inspection; retry forbidden"
        )
    final_present = paths.final.exists() or paths.final.is_symlink()
    evidence_present = paths.evidence.exists() or paths.evidence.is_symlink()
    if final_present:
        if paths.final.is_symlink() or not paths.final.is_dir():
            raise CrossBenchmarkDivergenceVerifierV2Error(
                "verification final is not a directory"
            )
        inventory = sorted(child.name for child in paths.final.iterdir())
        if inventory != [REPORT_LEAF]:
            raise CrossBenchmarkDivergenceVerifierV2Error(
                "verification final inventory differs"
            )
    if evidence_present:
        _require_regular(paths.evidence, paths.root, "verification evidence")
    if not final_present and not evidence_present:
        return "start"
    if final_present and not evidence_present:
        return "finalize-evidence"
    if final_present and evidence_present:
        return "skip"
    raise CrossBenchmarkDivergenceVerifierV2Error(
        "verification evidence exists without final report"
    )


def _capture_original_runner_current(root: Path, head: str) -> dict[str, Any]:
    files: dict[str, str] = {}
    for relative, expected_hash in contract.ORIGINAL_RUNNER_FILES.items():
        path = root / relative
        snapshot = _snapshot_file(path, root, relative)
        committed_hash = hashlib.sha256(_git_bytes(root, f"{head}:{relative}")).hexdigest()
        if snapshot.file_sha256 != expected_hash or committed_hash != expected_hash:
            raise CrossBenchmarkDivergenceVerifierV2Error(
                "original analysis runner bytes changed"
            )
        files[relative] = expected_hash
    return {
        "execution_commit": head,
        "execution_tree": _git(root, "rev-parse", "HEAD^{tree}"),
        "runner_source_files": files,
    }


def verify_production_inputs() -> tuple[ProductionInputSummary, VerificationContext]:
    paths = VerificationPaths.production()
    state = inspect_output_state(paths)
    allow_evidence = state in {"finalize-evidence", "skip"}
    execution = _capture_runner_execution(
        paths.root, allow_completed_evidence=allow_evidence
    )
    before = _capture_preserved_snapshots(paths)
    contract_summary = contract.verify_contract_file()
    if (
        contract_summary["contract_file_sha256"] != CONTRACT_FILE_SHA256
        or contract_summary["contract_semantic_sha256"] != CONTRACT_SEMANTIC_SHA256
        or contract_summary["contract_size_bytes"] != CONTRACT_SIZE_BYTES
    ):
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "correction contract summary differs"
        )
    after = _capture_preserved_snapshots(paths)
    if before != after:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "preserved inputs changed during input verification"
        )
    if state == "start":
        for relative in (RESULT_JSON_RELATIVE_PATH, RESULT_MARKDOWN_RELATIVE_PATH):
            tracked = subprocess.run(
                ["git", "ls-files", "--error-unmatch", relative],
                cwd=paths.root,
                capture_output=True,
                check=False,
            )
            if tracked.returncode == 0:
                raise CrossBenchmarkDivergenceVerifierV2Error(
                    "preserved result was tracked before corrected verification"
                )
    context = VerificationContext(
        execution=execution,
        fixed_results=_fixed_results_reference(),
        contract_reference=_fixed_contract_reference(),
        boundaries=deepcopy(
            _load_json(paths.correction_contract, paths.root, "correction contract")[
                "boundaries"
            ]
        ),
        preserved_snapshots=after,
    )
    return (
        ProductionInputSummary(
            contract_file_sha256=CONTRACT_FILE_SHA256,
            contract_semantic_sha256=CONTRACT_SEMANTIC_SHA256,
            execution_commit=execution["execution_commit"],
            execution_tree=execution["execution_tree"],
            preserved_result_file_count=2,
            resume_action=state,
            corrected_replay_performed=False,
        ),
        context,
    )


def _with_semantic(value: dict[str, Any]) -> dict[str, Any]:
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def _build_attempt_marker(context: VerificationContext) -> dict[str, Any]:
    value = {
        "automatic_retry_after_marker": False,
        "boundaries": deepcopy(context.boundaries),
        "contract": deepcopy(context.contract_reference),
        "execution": deepcopy(context.execution),
        "fixed_results": deepcopy(context.fixed_results),
        "scope": MARKER_SCOPE,
        "status": "corrected-verification-boundary-armed",
    }
    _with_semantic(value)
    _scan_raw_free(value)
    return value


def _marker_reference(marker_path: Path, paths: VerificationPaths) -> dict[str, Any]:
    marker = _load_json(marker_path, paths.root, "verification attempt marker")
    if marker.get("semantic_sha256") != semantic_sha256(marker):
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "verification marker semantic differs"
        )
    snapshot = _snapshot_file(marker_path, paths.root, "verification attempt marker")
    return {
        "file_sha256": snapshot.file_sha256,
        "semantic_sha256": marker["semantic_sha256"],
        "size_bytes": snapshot.size_bytes,
        "status": marker["status"],
    }


_CORRECTED_VERIFICATION = {
    "deterministic_expected_json_canonical_equality": True,
    "deterministic_markdown_byte_equality": True,
    "fixed_source_aggregate_revalidation": True,
    "mapping_entry_order_ignored": True,
    "mapping_exact_key_set_and_per_key_sha256": True,
    "raw_free_scan": True,
    "replay_performed": True,
    "result_claim_accepted": True,
    "stored_commit_tree_blob_and_ancestry": True,
}

_RAW_FREE = {
    "metric_or_decomposition_values_persisted": False,
    "raw_free": True,
    "row_level_values_persisted": False,
}


def _build_report(
    context: VerificationContext,
    preserved_execution: Mapping[str, Any],
    marker_reference: Mapping[str, Any],
) -> dict[str, Any]:
    value = {
        "boundaries": deepcopy(context.boundaries),
        "contract": deepcopy(context.contract_reference),
        "corrected_verification": deepcopy(_CORRECTED_VERIFICATION),
        "execution": {
            "corrected_verifier": deepcopy(context.execution),
            "preserved_result": deepcopy(dict(preserved_execution)),
        },
        "fixed_results": deepcopy(context.fixed_results),
        "marker_reference": deepcopy(dict(marker_reference)),
        "raw_free": deepcopy(_RAW_FREE),
        "scope": REPORT_SCOPE,
        "status": "verified",
    }
    _with_semantic(value)
    _scan_raw_free(value)
    return value


def _file_reference(path: Path, relative_path: str, root: Path) -> dict[str, Any]:
    value = _load_json(path, root, relative_path)
    snapshot = _snapshot_file(path, root, relative_path)
    return {
        "file_sha256": snapshot.file_sha256,
        "relative_path": relative_path,
        "semantic_sha256": value["semantic_sha256"],
        "size_bytes": snapshot.size_bytes,
    }


def _build_evidence(
    report: Mapping[str, Any],
    report_path: Path,
    paths: VerificationPaths,
) -> dict[str, Any]:
    corrected = deepcopy(report["corrected_verification"])
    corrected["local_report"] = _file_reference(
        report_path,
        f"{FINAL_RELATIVE_PATH}/{REPORT_LEAF}",
        paths.root,
    )
    value = {
        "boundaries": deepcopy(report["boundaries"]),
        "contract": deepcopy(report["contract"]),
        "corrected_verification": corrected,
        "execution": deepcopy(report["execution"]),
        "fixed_results": deepcopy(report["fixed_results"]),
        "raw_free": deepcopy(report["raw_free"]),
        "scope": EVIDENCE_SCOPE,
        "status": "verified",
    }
    _with_semantic(value)
    _scan_raw_free(value)
    return value


def _validate_marker_reference(value: Mapping[str, Any]) -> None:
    if (
        type(value) is not dict
        or set(value) != {"file_sha256", "semantic_sha256", "size_bytes", "status"}
        or not _is_hex(value.get("file_sha256"), (64,))
        or not _is_hex(value.get("semantic_sha256"), (64,))
        or type(value.get("size_bytes")) is not int
        or value["size_bytes"] <= 0
        or value.get("status") != "corrected-verification-boundary-armed"
    ):
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "verification marker reference differs"
        )


def _validate_execution_shape(value: Mapping[str, Any]) -> None:
    if type(value) is not dict or set(value) != {
        "execution_commit", "execution_tree", "runner_source_files"
    }:
        raise CrossBenchmarkDivergenceVerifierV2Error("execution schema differs")
    if (
        not _is_hex(value["execution_commit"], (40, 64))
        or not _is_hex(value["execution_tree"], (40, 64))
        or type(value["runner_source_files"]) is not dict
        or any(not _is_hex(item, (64,)) for item in value["runner_source_files"].values())
    ):
        raise CrossBenchmarkDivergenceVerifierV2Error("execution value differs")


def validate_report_structural(
    value: Mapping[str, Any],
    *,
    expected_context: VerificationContext | None = None,
) -> None:
    expected_fields = {
        "boundaries", "contract", "corrected_verification", "execution",
        "fixed_results", "marker_reference", "raw_free", "scope",
        "semantic_sha256", "status",
    }
    if type(value) is not dict or set(value) != expected_fields:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "verification report top-level schema differs"
        )
    if value.get("scope") != REPORT_SCOPE or value.get("status") != "verified":
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "verification report envelope differs"
        )
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "verification report semantic differs"
        )
    _validate_marker_reference(value.get("marker_reference"))
    execution = value.get("execution")
    if type(execution) is not dict or set(execution) != {
        "corrected_verifier", "preserved_result"
    }:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "verification report execution schema differs"
        )
    _validate_execution_shape(execution["corrected_verifier"])
    _validate_execution_shape(execution["preserved_result"])
    reconstructed_marker = _build_attempt_marker(
        VerificationContext(
            execution=deepcopy(execution["corrected_verifier"]),
            fixed_results=deepcopy(value["fixed_results"]),
            contract_reference=deepcopy(value["contract"]),
            boundaries=deepcopy(value["boundaries"]),
        )
    )
    reconstructed_payload = pretty_json_bytes(reconstructed_marker)
    expected_marker_reference = {
        "file_sha256": hashlib.sha256(reconstructed_payload).hexdigest(),
        "semantic_sha256": reconstructed_marker["semantic_sha256"],
        "size_bytes": len(reconstructed_payload),
        "status": reconstructed_marker["status"],
    }
    if canonical_json_bytes(value["marker_reference"]) != canonical_json_bytes(
        expected_marker_reference
    ):
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "verification marker reference is not reproducible"
        )
    if expected_context is not None:
        if (
            canonical_json_bytes(value["boundaries"])
            != canonical_json_bytes(expected_context.boundaries)
            or canonical_json_bytes(value["contract"])
            != canonical_json_bytes(expected_context.contract_reference)
            or canonical_json_bytes(value["fixed_results"])
            != canonical_json_bytes(expected_context.fixed_results)
        ):
            raise CrossBenchmarkDivergenceVerifierV2Error(
                "verification report fixed references differ"
            )
    if (
        canonical_json_bytes(value.get("corrected_verification"))
        != canonical_json_bytes(_CORRECTED_VERIFICATION)
        or canonical_json_bytes(value.get("raw_free"))
        != canonical_json_bytes(_RAW_FREE)
    ):
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "verification report policy differs"
        )
    _scan_raw_free(value)


def validate_evidence_structural(
    value: Mapping[str, Any],
    report: Mapping[str, Any],
    report_path: Path,
    paths: VerificationPaths,
) -> None:
    expected = _build_evidence(report, report_path, paths)
    if (
        type(value) is not dict
        or canonical_json_bytes(value) != canonical_json_bytes(expected)
        or value.get("semantic_sha256") != semantic_sha256(value)
    ):
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "verification evidence differs"
        )
    _scan_raw_free(value)


def _load_analysis_api() -> Any:
    from agent_tool_reliability.evaluation import (
        cross_benchmark_divergence_analysis as analysis,
    )

    return analysis


def _perform_corrected_replay(
    paths: VerificationPaths,
    context: VerificationContext,
) -> dict[str, Any]:
    before = _capture_preserved_snapshots(paths)
    if (
        context.preserved_snapshots is not None
        and before != context.preserved_snapshots
    ):
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "preserved result changed after input verification"
        )
    analysis = _load_analysis_api()
    actual = _load_json(paths.result_json, paths.root, "preserved result JSON")
    common._scan_raw_free(actual)
    original_contract_path = paths.root / contract.ORIGINAL_CONTRACT_RELATIVE_PATH
    if common._sha256_file(original_contract_path) != failure.EXPECTED_CONTRACT_FILE_SHA256:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "original analysis contract hash differs"
        )
    original_contract = analysis.prereg.verify_contract_file(paths.root)
    sources = analysis._load_production_sources(paths.root)
    stored_execution = actual.get("contract", {}).get("execution")
    current_original = _capture_original_runner_current(
        paths.root, context.execution["execution_commit"]
    )
    validate_corrected_stored_execution(
        stored_execution,
        current_original,
        paths.root,
    )
    expected = analysis.build_result(
        contract_reference={
            "file_sha256": analysis.CONTRACT_FILE_SHA256,
            "preregistration_commit": analysis.PREREGISTRATION_COMMIT,
            "semantic_sha256": analysis.CONTRACT_SEMANTIC_SHA256,
        },
        contract_value=original_contract,
        execution=stored_execution,
        sources=sources,
    )
    if common._canonical_json_bytes(actual) != common._canonical_json_bytes(expected):
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "preserved analysis JSON deterministic replay differs"
        )
    if paths.result_markdown.read_bytes() != analysis.render_markdown(expected):
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "preserved analysis Markdown deterministic replay differs"
        )
    after = _capture_preserved_snapshots(paths)
    if before != after:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "preserved result changed during corrected replay"
        )
    return deepcopy(dict(stored_execution))


def _validate_final_report(
    paths: VerificationPaths,
    context: VerificationContext,
) -> tuple[Path, dict[str, Any]]:
    report_path = paths.final / REPORT_LEAF
    report = _load_json(report_path, paths.root, "verification report")
    validate_report_structural(report, expected_context=context)
    current = _capture_runner_execution(
        paths.root, allow_completed_evidence=True
    )
    _validate_runner_execution(
        report["execution"]["corrected_verifier"], current, paths.root
    )
    current_original = _capture_original_runner_current(
        paths.root, current["execution_commit"]
    )
    validate_corrected_stored_execution(
        report["execution"]["preserved_result"],
        current_original,
        paths.root,
    )
    return report_path, report


def _summary(
    action: str,
    paths: VerificationPaths,
    report: Mapping[str, Any],
    evidence: Mapping[str, Any],
    *,
    replay: bool,
) -> VerificationSummary:
    return VerificationSummary(
        action=action,
        evidence_file_sha256=sha256_file(paths.evidence),
        evidence_semantic_sha256=evidence["semantic_sha256"],
        report_file_sha256=sha256_file(paths.final / REPORT_LEAF),
        report_semantic_sha256=report["semantic_sha256"],
        corrected_replay_performed=replay,
        result_claim_accepted=True,
    )


def verify_outputs_structural(*, action: str = "verified") -> VerificationSummary:
    paths = VerificationPaths.production()
    if inspect_output_state(paths) != "skip":
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "completed verification outputs are absent"
        )
    _, context = verify_production_inputs()
    report_path, report = _validate_final_report(paths, context)
    evidence = _load_json(paths.evidence, paths.root, "verification evidence")
    validate_evidence_structural(evidence, report, report_path, paths)
    return _summary(action, paths, report, evidence, replay=False)


def strict_replay() -> VerificationSummary:
    paths = VerificationPaths.production()
    if inspect_output_state(paths) != "skip":
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "verified evidence is required before strict replay"
        )
    _, context = verify_production_inputs()
    report_path, report = _validate_final_report(paths, context)
    evidence = _load_json(paths.evidence, paths.root, "verification evidence")
    validate_evidence_structural(evidence, report, report_path, paths)
    replayed_execution = _perform_corrected_replay(paths, context)
    if canonical_json_bytes(replayed_execution) != canonical_json_bytes(
        report["execution"]["preserved_result"]
    ):
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "strict replay preserved execution differs"
        )
    return _summary("strict-replayed", paths, report, evidence, replay=True)


def _finalize_evidence(
    paths: VerificationPaths,
    context: VerificationContext,
    *,
    action: str,
) -> VerificationSummary:
    before = (
        _capture_preserved_snapshots(paths)
        if context.preserved_snapshots is not None
        else None
    )
    if before is not None and before != context.preserved_snapshots:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "preserved result changed before evidence publication"
        )
    report_path, report = _validate_final_report(paths, context)
    evidence = _build_evidence(report, report_path, paths)
    _publish_evidence_no_clobber(
        paths.evidence, pretty_json_bytes(evidence), paths.root
    )
    actual = _load_json(paths.evidence, paths.root, "verification evidence")
    validate_evidence_structural(actual, report, report_path, paths)
    if before is not None and _capture_preserved_snapshots(paths) != before:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "preserved result changed during evidence publication"
        )
    return _summary(action, paths, report, actual, replay=False)


def run_verification_transaction() -> VerificationSummary:
    paths = VerificationPaths.production()
    summary, context = verify_production_inputs()
    if summary.resume_action == "skip":
        return verify_outputs_structural(action="skip")
    if summary.resume_action == "finalize-evidence":
        return _finalize_evidence(
            paths, context, action="finalized-evidence"
        )
    _ensure_directory(paths.candidate.parent, paths.root)
    _assert_path(paths.candidate.parent, paths.root, must_exist=True)
    os.mkdir(paths.candidate, 0o700)
    _fsync_directory(paths.candidate.parent)
    marker = _build_attempt_marker(context)
    marker_path = paths.candidate / ATTEMPT_LEAF
    _write_exclusive(marker_path, pretty_json_bytes(marker), paths.root)
    preserved_execution = _perform_corrected_replay(paths, context)
    marker_reference = _marker_reference(marker_path, paths)
    report = _build_report(context, preserved_execution, marker_reference)
    report_path = paths.candidate / REPORT_LEAF
    _write_exclusive(report_path, pretty_json_bytes(report), paths.root)
    candidate_report = _load_json(
        report_path, paths.root, "candidate verification report"
    )
    validate_report_structural(candidate_report, expected_context=context)
    if canonical_json_bytes(candidate_report) != canonical_json_bytes(report):
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "candidate verification report differs after publication"
        )
    if _load_json(marker_path, paths.root, "verification marker") != marker:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "verification marker changed during corrected replay"
        )
    current = _capture_runner_execution(
        paths.root, allow_completed_evidence=False
    )
    if current != context.execution:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "corrected verifier execution changed during replay"
        )
    if (
        context.preserved_snapshots is not None
        and _capture_preserved_snapshots(paths) != context.preserved_snapshots
    ):
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "preserved result changed before verification publication"
        )
    marker_path.unlink()
    _fsync_directory(paths.candidate)
    _rename_directory_no_replace(paths.candidate, paths.final)
    return _finalize_evidence(paths, context, action="verified-result")


def _validate_fixture_paths(paths: VerificationPaths) -> None:
    project = PROJECT_ROOT.resolve()
    root = paths.root.resolve()
    if root == project or root in project.parents or project in root.parents:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "fixture verification namespace overlaps project"
        )


def _fixture_context() -> VerificationContext:
    execution = {
        "execution_commit": "1" * 40,
        "execution_tree": "2" * 40,
        "runner_source_files": {
            relative: hashlib.sha256(relative.encode("utf-8")).hexdigest()
            for relative in RUNNER_RELATIVE_PATHS
        },
    }
    return VerificationContext(
        execution=execution,
        fixed_results=_fixed_results_reference(),
        contract_reference=_fixed_contract_reference(),
        boundaries={
            "causal_or_significance_claim_allowed": False,
            "corrected_aggregate_replay_allowed": True,
            "fit_prediction_or_tool_operation_allowed": False,
            "new_policy_prompt_threshold_or_winner_selection_allowed": False,
            "pooled_cross_population_effect_allowed": False,
            "result_bytes_delete_move_modify_or_overwrite_allowed": False,
            "result_metric_interpretation_during_correction_allowed": False,
            "row_level_values_or_manual_case_inspection_allowed": False,
        },
    )


def run_fixture_transaction(
    paths: VerificationPaths,
    replay: Callable[[Path], Mapping[str, Any]],
    *,
    crash_after_final: bool = False,
) -> VerificationSummary:
    """Exercise the lifecycle with a tiny injected non-production replay."""

    _validate_fixture_paths(paths)
    state = inspect_output_state(paths)
    context = _fixture_context()
    if state == "skip":
        report_path = paths.final / REPORT_LEAF
        report = _load_json(report_path, paths.root, "fixture report")
        validate_report_structural(report, expected_context=context)
        evidence = _load_json(paths.evidence, paths.root, "fixture evidence")
        validate_evidence_structural(evidence, report, report_path, paths)
        return _summary("skip", paths, report, evidence, replay=False)
    if state == "finalize-evidence":
        report_path = paths.final / REPORT_LEAF
        report = _load_json(report_path, paths.root, "fixture report")
        validate_report_structural(report, expected_context=context)
        evidence = _build_evidence(report, report_path, paths)
        _publish_evidence_no_clobber(
            paths.evidence, pretty_json_bytes(evidence), paths.root
        )
        return _summary("finalized-evidence", paths, report, evidence, replay=False)
    _ensure_directory(paths.candidate.parent, paths.root)
    os.mkdir(paths.candidate, 0o700)
    _fsync_directory(paths.candidate.parent)
    marker = _build_attempt_marker(context)
    marker_path = paths.candidate / ATTEMPT_LEAF
    _write_exclusive(marker_path, pretty_json_bytes(marker), paths.root)
    preserved_execution = dict(replay(marker_path))
    _validate_execution_shape(preserved_execution)
    report = _build_report(
        context, preserved_execution, _marker_reference(marker_path, paths)
    )
    report_path = paths.candidate / REPORT_LEAF
    _write_exclusive(report_path, pretty_json_bytes(report), paths.root)
    validate_report_structural(
        _load_json(report_path, paths.root, "fixture candidate report"),
        expected_context=context,
    )
    marker_path.unlink()
    _fsync_directory(paths.candidate)
    _rename_directory_no_replace(paths.candidate, paths.final)
    if crash_after_final:
        raise CrossBenchmarkDivergenceVerifierV2Error(
            "injected crash after final publication"
        )
    report_path = paths.final / REPORT_LEAF
    evidence = _build_evidence(report, report_path, paths)
    _publish_evidence_no_clobber(
        paths.evidence, pretty_json_bytes(evidence), paths.root
    )
    return _summary("verified-result", paths, report, evidence, replay=True)
