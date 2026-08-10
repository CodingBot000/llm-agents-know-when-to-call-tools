"""Non-numeric recovery for the preserved ToolFailBench materialization v1.

The production transaction creates a durable recovery marker before it imports
the original runner or reads the preserved candidate.  It then applies the
preregistered runtime-schema correction, verifies the full local report/tensor,
and publishes only a raw-free recovery attestation in a disjoint namespace.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import ctypes
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Mapping
import warnings

from agent_tool_reliability.evaluation import (
    toolfailbench_routing_pilot_recovery_contract as contract,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONTRACT_PATH = PROJECT_ROOT / contract.CONTRACT_RELATIVE_PATH
EXPECTED_CONTRACT_FILE_SHA256 = (
    "c9bdc8d983a40c99548e6546d506a64c60b5e94880c15aca448f711745bf15df"
)
EXPECTED_CONTRACT_SEMANTIC_SHA256 = (
    "fb17f05f1035091b88523babf82683b313475ac692eb9fca038d46f21811f5b4"
)
PREREGISTRATION_COMMIT = "617fa8b6d9aa4ae272793b6b93d49bf7869ab205"
PREREGISTRATION_TREE = "7e1e37768835f6de65398f3d075df7e5cfeeb0ed"
RUNNER_RELATIVE_PATHS = contract.PLANNED_RUNNER_RELATIVE_PATHS
MARKER_STATUS = "toolfailbench-materialization-recovery-v2-boundary-armed"
REPORT_STATUS = "recovery-complete"
EVIDENCE_STATUS = "recovery-evidence-complete"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_FORBIDDEN_KEYS = {
    "answer", "answers", "decoded_text", "feature_values", "hidden_states",
    "input_ids", "instruction", "instructions", "label", "labels", "logit",
    "logits", "messages", "prediction", "predictions", "probabilities",
    "prompt", "prompts", "records", "row_ids", "selected_tool", "task_id",
    "task_ids", "token_ids", "tool_payload", "tools",
}


class ToolFailBenchRecoveryError(RuntimeError):
    """The recovery context, candidate, or artifact is inconsistent."""


@dataclass(frozen=True, slots=True)
class RecoveryPaths:
    root: Path
    source_candidate: Path
    candidate: Path
    final: Path
    evidence: Path

    @classmethod
    def production(cls) -> "RecoveryPaths":
        return cls(
            root=PROJECT_ROOT,
            source_candidate=PROJECT_ROOT / contract.SOURCE_CANDIDATE_RELATIVE_PATH,
            candidate=PROJECT_ROOT / contract.RECOVERY_CANDIDATE_RELATIVE_PATH,
            final=PROJECT_ROOT / contract.RECOVERY_FINAL_RELATIVE_PATH,
            evidence=PROJECT_ROOT / contract.RECOVERY_EVIDENCE_RELATIVE_PATH,
        )

    @classmethod
    def fixture(cls, root: Path) -> "RecoveryPaths":
        resolved = root.resolve()
        if resolved == PROJECT_ROOT or PROJECT_ROOT in resolved.parents or resolved in PROJECT_ROOT.parents:
            raise ToolFailBenchRecoveryError("fixture root overlaps production repository")
        return cls(
            root=resolved,
            source_candidate=resolved / "source/.v1.candidate",
            candidate=resolved / "local/.recovery-v2.candidate",
            final=resolved / "local/recovery-v2",
            evidence=resolved / "manifest/recovery-v2.json",
        )

    @property
    def marker(self) -> Path:
        return self.candidate / contract.RECOVERY_MARKER_NAME

    @property
    def candidate_report(self) -> Path:
        return self.candidate / contract.RECOVERY_REPORT_NAME

    @property
    def final_report(self) -> Path:
        return self.final / contract.RECOVERY_REPORT_NAME


@dataclass(frozen=True, slots=True)
class RecoveryContext:
    execution: Mapping[str, Any]
    contract_file_sha256: str
    failure_evidence_file_sha256: str


@dataclass(frozen=True, slots=True)
class RecoverySummary:
    action: str
    source_candidate_read: bool
    full_candidate_verified: bool
    generation_performed: bool
    feature_forward_performed: bool
    prediction_or_metric_computed: bool
    probe_fit_or_refit_performed: bool
    tool_execution_performed: bool
    evidence_file_sha256: str | None
    evidence_semantic_sha256: str | None


@dataclass(frozen=True, slots=True)
class FileSnapshot:
    inode: int
    mode: int
    size_bytes: int
    modified_time_ns: int
    file_sha256: str


def _validate_json(value: Any, path: str = "$") -> None:
    if value is None or type(value) in {bool, int, str}:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise ToolFailBenchRecoveryError(f"non-finite JSON at {path}")
        return
    if type(value) is list:
        for index, child in enumerate(value):
            _validate_json(child, f"{path}[{index}]")
        return
    if type(value) is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise ToolFailBenchRecoveryError(f"non-string JSON key at {path}")
            _validate_json(child, f"{path}.{key}")
        return
    raise ToolFailBenchRecoveryError(f"unsupported JSON at {path}")


def canonical_json_bytes(value: Any) -> bytes:
    _validate_json(value)
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def pretty_json_bytes(value: Mapping[str, Any]) -> bytes:
    _validate_json(value)
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_sha256(value: Mapping[str, Any]) -> str:
    return sha256_bytes(
        canonical_json_bytes(
            {key: child for key, child in value.items() if key != "semantic_sha256"}
        )
    )


def _exact_json_equal(left: Any, right: Any) -> bool:
    return canonical_json_bytes(left) == canonical_json_bytes(right)


def _scan_raw_free(value: Any, path: str = "$") -> None:
    if type(value) is dict:
        for key, child in value.items():
            if key in _FORBIDDEN_KEYS:
                raise ToolFailBenchRecoveryError(f"forbidden key at {path}.{key}")
            _scan_raw_free(child, f"{path}.{key}")
    elif type(value) is list:
        for index, child in enumerate(value):
            _scan_raw_free(child, f"{path}[{index}]")


def _assert_no_symlink(path: Path, *, root: Path, allow_missing: bool) -> None:
    try:
        relative = path.relative_to(root)
    except ValueError:
        raise ToolFailBenchRecoveryError("path escapes recovery root") from None
    current = root
    if current.is_symlink():
        raise ToolFailBenchRecoveryError("recovery root is a symlink")
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ToolFailBenchRecoveryError(
                f"symlink path component is forbidden: {current}"
            )
        if not current.exists():
            if allow_missing:
                return
            raise ToolFailBenchRecoveryError(f"required path is absent: {current}")


def _load_json(path: Path, *, root: Path, label: str) -> dict[str, Any]:
    _assert_no_symlink(path, root=root, allow_missing=False)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ToolFailBenchRecoveryError(
            f"{label} is not strict JSON: {type(error).__name__}"
        ) from None
    if type(value) is not dict:
        raise ToolFailBenchRecoveryError(f"{label} must be an object")
    _validate_json(value)
    return value


def _snapshot_file(path: Path, *, root: Path, label: str) -> FileSnapshot:
    _assert_no_symlink(path, root=root, allow_missing=False)
    before = path.stat(follow_symlinks=False)
    if not stat.S_ISREG(before.st_mode):
        raise ToolFailBenchRecoveryError(f"{label} is not a regular file")
    digest = sha256_file(path)
    after = path.stat(follow_symlinks=False)
    identity = lambda value: (
        value.st_ino, value.st_mode, value.st_size, value.st_mtime_ns
    )
    if identity(before) != identity(after):
        raise ToolFailBenchRecoveryError(f"{label} changed while hashing")
    return FileSnapshot(
        inode=after.st_ino,
        mode=after.st_mode,
        size_bytes=after.st_size,
        modified_time_ns=after.st_mtime_ns,
        file_sha256=digest,
    )


def _source_snapshots(paths: RecoveryPaths) -> dict[str, FileSnapshot]:
    _assert_no_symlink(paths.source_candidate, root=paths.root, allow_missing=False)
    if not paths.source_candidate.is_dir() or {
        item.name for item in paths.source_candidate.iterdir()
    } != set(contract.SOURCE_FILES):
        raise ToolFailBenchRecoveryError("source candidate inventory differs")
    result: dict[str, FileSnapshot] = {}
    for name, expected in contract.SOURCE_FILES.items():
        snapshot = _snapshot_file(
            paths.source_candidate / name,
            root=paths.root,
            label=f"source candidate {name}",
        )
        if (
            snapshot.file_sha256 != expected["file_sha256"]
            or snapshot.size_bytes != expected["size_bytes"]
        ):
            raise ToolFailBenchRecoveryError(f"source candidate {name} bytes differ")
        result[name] = snapshot
    return result


def _run_git(*arguments: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if check and result.returncode != 0:
        raise ToolFailBenchRecoveryError(f"git {' '.join(arguments)} failed")
    return result.stdout.strip()


def _is_ancestor(ancestor: str, descendant: str) -> bool:
    return subprocess.run(
        ["git", "merge-base", "--is-ancestor", ancestor, descendant],
        cwd=PROJECT_ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    ).returncode == 0


def _capture_execution(*, require_clean: bool) -> dict[str, Any]:
    commit = _run_git("rev-parse", "HEAD")
    tree = _run_git("rev-parse", "HEAD^{tree}")
    if not _is_ancestor(PREREGISTRATION_COMMIT, commit):
        raise ToolFailBenchRecoveryError("recovery commit is not a prereg descendant")
    if _run_git("show", "-s", "--format=%T", PREREGISTRATION_COMMIT) != PREREGISTRATION_TREE:
        raise ToolFailBenchRecoveryError("preregistration tree differs")
    if require_clean and _run_git("status", "--porcelain", "--untracked-files=all"):
        raise ToolFailBenchRecoveryError("tracked/untracked worktree is not clean")
    files: dict[str, dict[str, Any]] = {}
    for relative in RUNNER_RELATIVE_PATHS:
        path = PROJECT_ROOT / relative
        _assert_no_symlink(path, root=PROJECT_ROOT, allow_missing=False)
        if _run_git("ls-files", "--error-unmatch", relative, check=False) != relative:
            raise ToolFailBenchRecoveryError(f"runner file is not tracked: {relative}")
        working = path.read_bytes()
        committed = subprocess.run(
            ["git", "show", f"HEAD:{relative}"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=False,
        )
        if committed.returncode != 0 or committed.stdout != working:
            raise ToolFailBenchRecoveryError(f"runner bytes differ from HEAD: {relative}")
        files[relative] = {
            "file_sha256": sha256_bytes(working),
            "size_bytes": len(working),
        }
    return {
        "execution_commit": commit,
        "execution_tree": tree,
        "files": files,
        "files_sha256": sha256_bytes(canonical_json_bytes(files)),
        "preregistration_commit": PREREGISTRATION_COMMIT,
        "preregistration_tree": PREREGISTRATION_TREE,
        "tracked_worktree_clean_before_attempt": bool(require_clean),
    }


def _validate_stored_execution(value: Any) -> dict[str, Any]:
    if type(value) is not dict or set(value) != {
        "execution_commit", "execution_tree", "files", "files_sha256",
        "preregistration_commit", "preregistration_tree",
        "tracked_worktree_clean_before_attempt",
    }:
        raise ToolFailBenchRecoveryError("stored execution schema differs")
    commit = value["execution_commit"]
    if (
        type(commit) is not str
        or not re.fullmatch(r"[0-9a-f]{40}", commit)
        or value["preregistration_commit"] != PREREGISTRATION_COMMIT
        or value["preregistration_tree"] != PREREGISTRATION_TREE
        or value["tracked_worktree_clean_before_attempt"] is not True
        or not _is_ancestor(PREREGISTRATION_COMMIT, commit)
        or _run_git("show", "-s", "--format=%T", commit) != value["execution_tree"]
    ):
        raise ToolFailBenchRecoveryError("stored execution provenance differs")
    files = value["files"]
    if type(files) is not dict or set(files) != set(RUNNER_RELATIVE_PATHS):
        raise ToolFailBenchRecoveryError("stored runner inventory differs")
    for relative, reference in files.items():
        path = PROJECT_ROOT / relative
        _assert_no_symlink(path, root=PROJECT_ROOT, allow_missing=False)
        committed = subprocess.run(
            ["git", "show", f"{commit}:{relative}"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            check=False,
        )
        if (
            committed.returncode != 0
            or type(reference) is not dict
            or set(reference) != {"file_sha256", "size_bytes"}
            or reference["file_sha256"] != sha256_bytes(committed.stdout)
            or reference["size_bytes"] != len(committed.stdout)
            or path.read_bytes() != committed.stdout
        ):
            raise ToolFailBenchRecoveryError(f"stored runner file differs: {relative}")
    if value["files_sha256"] != sha256_bytes(canonical_json_bytes(files)):
        raise ToolFailBenchRecoveryError("stored runner aggregate differs")
    return dict(value)


def _contract_header_only() -> None:
    _assert_no_symlink(CONTRACT_PATH, root=PROJECT_ROOT, allow_missing=False)
    if sha256_file(CONTRACT_PATH) != EXPECTED_CONTRACT_FILE_SHA256:
        raise ToolFailBenchRecoveryError("recovery contract bytes differ")
    value = _load_json(CONTRACT_PATH, root=PROJECT_ROOT, label="recovery contract")
    if value.get("semantic_sha256") != EXPECTED_CONTRACT_SEMANTIC_SHA256:
        raise ToolFailBenchRecoveryError("recovery contract semantic differs")
    failure = PROJECT_ROOT / contract.FAILURE_EVIDENCE_RELATIVE_PATH
    _assert_no_symlink(failure, root=PROJECT_ROOT, allow_missing=False)
    if sha256_file(failure) != contract.FAILURE_EVIDENCE_SHA256:
        raise ToolFailBenchRecoveryError("failure evidence bytes differ")


def verify_recovery_input(*, require_clean: bool = True) -> RecoveryContext:
    summary = contract.verify_contract_file()
    if (
        summary["contract_file_sha256"] != EXPECTED_CONTRACT_FILE_SHA256
        or summary["contract_semantic_sha256"] != EXPECTED_CONTRACT_SEMANTIC_SHA256
    ):
        raise ToolFailBenchRecoveryError("recovery contract verification differs")
    execution = _capture_execution(require_clean=require_clean)
    paths = RecoveryPaths.production()
    _source_snapshots(paths)
    return RecoveryContext(
        execution=execution,
        contract_file_sha256=EXPECTED_CONTRACT_FILE_SHA256,
        failure_evidence_file_sha256=contract.FAILURE_EVIDENCE_SHA256,
    )


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _mkdir_exclusive(path: Path, *, root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink(path.parent, root=root, allow_missing=False)
    try:
        path.mkdir()
    except FileExistsError as error:
        raise ToolFailBenchRecoveryError("existing recovery candidate blocks attempt") from error
    _fsync_directory(path.parent)


def _write_exclusive(path: Path, payload: bytes, *, root: Path) -> None:
    _assert_no_symlink(path.parent, root=root, allow_missing=False)
    try:
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as error:
        raise ToolFailBenchRecoveryError(f"existing artifact blocks write: {path}") from error
    with os.fdopen(descriptor, "wb") as destination:
        destination.write(payload)
        destination.flush()
        os.fsync(destination.fileno())
    _fsync_directory(path.parent)


def _write_no_clobber(path: Path, payload: bytes, *, root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink(path.parent, root=root, allow_missing=False)
    _assert_no_symlink(path, root=root, allow_missing=True)
    if path.exists() or path.is_symlink():
        if path.is_file() and not path.is_symlink() and path.read_bytes() == payload:
            return
        raise ToolFailBenchRecoveryError("refusing to overwrite distinct evidence")
    candidate: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".candidate",
            delete=False,
        ) as destination:
            candidate = Path(destination.name)
            destination.write(payload)
            destination.flush()
            os.fsync(destination.fileno())
        os.link(candidate, path, follow_symlinks=False)
        _fsync_directory(path.parent)
    except FileExistsError:
        if not path.is_file() or path.is_symlink() or path.read_bytes() != payload:
            raise ToolFailBenchRecoveryError("evidence publish lost race") from None
    finally:
        if candidate is not None and candidate.exists():
            candidate.unlink()


def _rename_directory_no_replace(source: Path, destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise ToolFailBenchRecoveryError("competing final directory exists")
    if sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        renameatx_np = libc.renameatx_np
        renameatx_np.argtypes = [
            ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p,
            ctypes.c_uint,
        ]
        renameatx_np.restype = ctypes.c_int
        result = renameatx_np(
            -2, os.fsencode(source), -2, os.fsencode(destination), 0x00000004
        )
        if result != 0:
            number = ctypes.get_errno()
            if number == errno.EEXIST:
                raise ToolFailBenchRecoveryError("competing final directory exists")
            raise ToolFailBenchRecoveryError(
                f"exclusive directory rename failed: errno={number}"
            )
    else:
        try:
            os.rename(source, destination)
        except FileExistsError as error:
            raise ToolFailBenchRecoveryError("competing final directory exists") from error
    _fsync_directory(destination.parent)


def _evidence_orphans(path: Path) -> tuple[Path, ...]:
    if not path.parent.exists():
        return ()
    return tuple(sorted(path.parent.glob(f".{path.name}.*.candidate")))


def inspect_recovery_state(paths: RecoveryPaths | None = None) -> str:
    active = paths or RecoveryPaths.production()
    for path in (active.candidate, active.final, active.evidence):
        _assert_no_symlink(path, root=active.root, allow_missing=True)
    if _evidence_orphans(active.evidence):
        raise ToolFailBenchRecoveryError("orphan recovery evidence blocks progress")
    if active.candidate.exists() or active.candidate.is_symlink():
        raise ToolFailBenchRecoveryError("recovery candidate requires inspection; retry forbidden")
    final = active.final.exists()
    evidence = active.evidence.exists()
    if evidence and not final:
        raise ToolFailBenchRecoveryError("recovery evidence exists without final report")
    if not final:
        return "start"
    if not active.final.is_dir() or {item.name for item in active.final.iterdir()} != {
        contract.RECOVERY_REPORT_NAME
    }:
        raise ToolFailBenchRecoveryError("recovery final inventory differs")
    return "skip" if evidence else "finalize_evidence"


def _marker_value(context: RecoveryContext) -> dict[str, Any]:
    value: dict[str, Any] = {
        "attempt_number": 1,
        "boundaries": {
            "automatic_retry_allowed": False,
            "evaluation_allowed": False,
            "numerical_reexecution_allowed": False,
            "source_candidate_read_may_start_after_marker_fsync": True,
            "source_candidate_mutation_allowed": False,
        },
        "contract_file_sha256": context.contract_file_sha256,
        "execution": dict(context.execution),
        "failure_evidence_file_sha256": context.failure_evidence_file_sha256,
        "marker_version": 2,
        "scope": contract.SCOPE,
        "source_expected_files": {
            name: dict(reference) for name, reference in contract.SOURCE_FILES.items()
        },
        "status": MARKER_STATUS,
    }
    value["semantic_sha256"] = semantic_sha256(value)
    return value


def _file_reference(path: Path, *, root: Path) -> dict[str, Any]:
    snapshot = _snapshot_file(path, root=root, label=path.name)
    return {
        "file_sha256": snapshot.file_sha256,
        "relative_path": path.relative_to(root).as_posix(),
        "size_bytes": snapshot.size_bytes,
    }


def _corrected_runtime_validator(value: Any) -> None:
    expected_keys = {
        "attention_implementation", "base_model_class", "checkpoint_load_seconds",
        "device_transfer_seconds", "floating_parameter_dtypes",
        "input_output_embeddings_tied", "loading_info_counts", "model_class",
        "model_memory_footprint_bytes", "parameter_devices",
        "runtime_parameter_count", "silent_device_fallback",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise ToolFailBenchRecoveryError("model runtime schema differs")
    if (
        value["model_class"] != "Qwen3ForCausalLM"
        or value["runtime_parameter_count"] != 1_720_574_976
        or value["input_output_embeddings_tied"] is not True
        or value["attention_implementation"] != "eager"
        or value["silent_device_fallback"] is not False
        or value["parameter_devices"] != ["mps"]
        or value["floating_parameter_dtypes"] != ["float16"]
        or type(value["model_memory_footprint_bytes"]) is not int
        or value["model_memory_footprint_bytes"] <= 0
        or type(value["checkpoint_load_seconds"]) is not float
        or value["checkpoint_load_seconds"] < 0
        or type(value["device_transfer_seconds"]) is not float
        or value["device_transfer_seconds"] < 0
        or value["loading_info_counts"] != {
            "error_msgs": 0,
            "mismatched_keys": 0,
            "missing_keys": 0,
            "unexpected_keys": 0,
        }
    ):
        raise ToolFailBenchRecoveryError("model runtime value differs")


def _full_source_verification(paths: RecoveryPaths) -> Mapping[str, Any]:
    if paths != RecoveryPaths.production():
        raise ToolFailBenchRecoveryError("full source verification requires production paths")
    contract.verify_contract_file()
    before = _source_snapshots(paths)
    from agent_tool_reliability.agent import toolfailbench_routing_pilot as original

    report = original._load_json(
        paths.source_candidate / "materialization.v1.json", "source report"
    )
    context = original._readonly_materialization_context(report)
    original_validator = original._validate_model_runtime
    try:
        original._validate_model_runtime = _corrected_runtime_validator
        original.validate_materialization_report(
            report,
            context=context,
            tensor_path=paths.source_candidate / "features.v1.safetensors",
            expected_marker_reference=original._file_reference(
                paths.source_candidate / "attempt.v1.json", root=PROJECT_ROOT
            ),
        )
    finally:
        original._validate_model_runtime = original_validator
    after = _source_snapshots(paths)
    if before != after:
        raise ToolFailBenchRecoveryError("source candidate changed during verification")
    return {
        "pilot_rows": len(report["records"]),
        "report_semantic_sha256": report["semantic_sha256"],
        "records_sha256": report["records_sha256"],
        "source_files": {
            name: {
                "file_sha256": snapshot.file_sha256,
                "size_bytes": snapshot.size_bytes,
            }
            for name, snapshot in sorted(after.items())
        },
    }


def _fatal_warning(label: str, operation: Callable[[], Mapping[str, Any]]) -> Mapping[str, Any]:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            return operation()
    except Warning as warning:
        raise ToolFailBenchRecoveryError(
            f"{label} emitted fatal {type(warning).__name__}"
        ) from None


def _build_report(
    *, context: RecoveryContext, marker_reference: Mapping[str, Any],
    verification: Mapping[str, Any],
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "boundaries": {
            "evaluation_metric_computed": False,
            "feature_forward_reexecuted": False,
            "generation_reexecuted": False,
            "probe_fit_or_refit_performed": False,
            "source_candidate_modified": False,
            "tool_execution_performed": False,
        },
        "checks": {
            "corrected_runtime_schema": True,
            "full_source_report_tensor_validation": True,
            "source_candidate_bytes_immutable": True,
        },
        "contract": {
            "file_sha256": EXPECTED_CONTRACT_FILE_SHA256,
            "semantic_sha256": EXPECTED_CONTRACT_SEMANTIC_SHA256,
        },
        "execution": dict(context.execution),
        "failure_evidence_file_sha256": contract.FAILURE_EVIDENCE_SHA256,
        "marker_reference": dict(marker_reference),
        "recovery_version": 2,
        "scope": contract.SCOPE,
        "source_candidate": dict(verification),
        "status": REPORT_STATUS,
    }
    value["semantic_sha256"] = semantic_sha256(value)
    _scan_raw_free(value)
    return value


def validate_recovery_report(value: Mapping[str, Any]) -> None:
    expected_keys = {
        "boundaries", "checks", "contract", "execution",
        "failure_evidence_file_sha256", "marker_reference", "recovery_version",
        "scope", "semantic_sha256", "source_candidate", "status",
    }
    if type(value) is not dict or set(value) != expected_keys:
        raise ToolFailBenchRecoveryError("recovery report schema differs")
    if (
        value["semantic_sha256"] != semantic_sha256(value)
        or value["scope"] != contract.SCOPE
        or value["status"] != REPORT_STATUS
        or type(value["recovery_version"]) is not int
        or value["recovery_version"] != 2
        or not _exact_json_equal(value["contract"], {
            "file_sha256": EXPECTED_CONTRACT_FILE_SHA256,
            "semantic_sha256": EXPECTED_CONTRACT_SEMANTIC_SHA256,
        })
        or value["failure_evidence_file_sha256"] != contract.FAILURE_EVIDENCE_SHA256
        or not _exact_json_equal(value["boundaries"], {
            "evaluation_metric_computed": False,
            "feature_forward_reexecuted": False,
            "generation_reexecuted": False,
            "probe_fit_or_refit_performed": False,
            "source_candidate_modified": False,
            "tool_execution_performed": False,
        })
        or not _exact_json_equal(value["checks"], {
            "corrected_runtime_schema": True,
            "full_source_report_tensor_validation": True,
            "source_candidate_bytes_immutable": True,
        })
    ):
        raise ToolFailBenchRecoveryError("recovery report envelope differs")
    _validate_stored_execution(value["execution"])
    marker = value["marker_reference"]
    if (
        type(marker) is not dict
        or set(marker) != {"file_sha256", "relative_path", "size_bytes"}
        or not isinstance(marker["file_sha256"], str)
        or not _SHA256.fullmatch(marker["file_sha256"])
        or type(marker["size_bytes"]) is not int
        or marker["size_bytes"] <= 0
        or marker["relative_path"]
        != f"{contract.RECOVERY_CANDIDATE_RELATIVE_PATH}/{contract.RECOVERY_MARKER_NAME}"
    ):
        raise ToolFailBenchRecoveryError("recovery marker reference differs")
    source = value["source_candidate"]
    if (
        type(source) is not dict
        or set(source) != {
            "pilot_rows", "records_sha256", "report_semantic_sha256", "source_files"
        }
        or type(source["pilot_rows"]) is not int
        or source["pilot_rows"] != 40
        or source["records_sha256"]
        != "f1a338500b3077662b171b89d44879350f4402ab81ef5fe45b679c7cef6753f9"
        or source["report_semantic_sha256"]
        != "cd11fd02139306c3ccda67000dd5ff0f24a34ad0d20827fcff82db818a1f650f"
        or not _exact_json_equal(
            source["source_files"],
            {name: dict(reference) for name, reference in contract.SOURCE_FILES.items()},
        )
    ):
        raise ToolFailBenchRecoveryError("recovery source summary differs")
    _scan_raw_free(value)


def _build_evidence(report: Mapping[str, Any], report_path: Path, *, root: Path) -> dict[str, Any]:
    value: dict[str, Any] = {
        "boundaries": dict(report["boundaries"]),
        "contract": dict(report["contract"]),
        "evidence_version": 2,
        "execution": dict(report["execution"]),
        "failure_evidence_file_sha256": contract.FAILURE_EVIDENCE_SHA256,
        "local_recovery_report": _file_reference(report_path, root=root),
        "pilot_rows": 40,
        "recovered_source": {
            "report_semantic_sha256": report["source_candidate"][
                "report_semantic_sha256"
            ],
            "source_files": dict(report["source_candidate"]["source_files"]),
        },
        "recovery_report_semantic_sha256": report["semantic_sha256"],
        "scope": f"{contract.SCOPE}-evidence",
        "status": EVIDENCE_STATUS,
    }
    value["semantic_sha256"] = semantic_sha256(value)
    _scan_raw_free(value)
    return value


def validate_recovery_evidence(
    value: Mapping[str, Any], *, report: Mapping[str, Any], report_path: Path,
    root: Path,
) -> None:
    expected = _build_evidence(report, report_path, root=root)
    if type(value) is not dict or canonical_json_bytes(value) != canonical_json_bytes(expected):
        raise ToolFailBenchRecoveryError("recovery evidence differs")
    if value.get("semantic_sha256") != semantic_sha256(value):
        raise ToolFailBenchRecoveryError("recovery evidence semantic hash differs")
    _scan_raw_free(value)


def _verify_final(paths: RecoveryPaths, *, require_evidence: bool) -> tuple[dict[str, Any], dict[str, Any] | None]:
    if not paths.final.is_dir() or {item.name for item in paths.final.iterdir()} != {
        contract.RECOVERY_REPORT_NAME
    }:
        raise ToolFailBenchRecoveryError("recovery final inventory differs")
    report = _load_json(paths.final_report, root=paths.root, label="recovery report")
    validate_recovery_report(report)
    _source_snapshots(paths)
    evidence: dict[str, Any] | None = None
    if paths.evidence.exists():
        evidence = _load_json(paths.evidence, root=paths.root, label="recovery evidence")
        validate_recovery_evidence(
            evidence, report=report, report_path=paths.final_report, root=paths.root
        )
    elif require_evidence:
        raise ToolFailBenchRecoveryError("recovery evidence is absent")
    return report, evidence


def _summary(
    *, action: str, source_read: bool, full_verified: bool,
    evidence_path: Path | None, root: Path,
) -> RecoverySummary:
    evidence = (
        _load_json(evidence_path, root=root, label="recovery evidence")
        if evidence_path is not None
        else None
    )
    return RecoverySummary(
        action=action,
        source_candidate_read=source_read,
        full_candidate_verified=full_verified,
        generation_performed=False,
        feature_forward_performed=False,
        prediction_or_metric_computed=False,
        probe_fit_or_refit_performed=False,
        tool_execution_performed=False,
        evidence_file_sha256=(sha256_file(evidence_path) if evidence_path else None),
        evidence_semantic_sha256=(evidence["semantic_sha256"] if evidence else None),
    )


def _begin_attempt(paths: RecoveryPaths, context: RecoveryContext) -> tuple[dict[str, Any], dict[str, Any]]:
    _mkdir_exclusive(paths.candidate, root=paths.root)
    marker = _marker_value(context)
    _write_exclusive(paths.marker, pretty_json_bytes(marker), root=paths.root)
    return marker, _file_reference(paths.marker, root=paths.root)


def _start_production_recovery(context: RecoveryContext) -> RecoverySummary:
    paths = RecoveryPaths.production()
    marker, marker_reference = _begin_attempt(paths, context)
    try:
        verification = _fatal_warning(
            "ToolFailBench recovery verification",
            lambda: _full_source_verification(paths),
        )
        if _load_json(paths.marker, root=paths.root, label="recovery marker") != marker:
            raise ToolFailBenchRecoveryError("recovery marker changed")
        report = _build_report(
            context=context,
            marker_reference=marker_reference,
            verification=verification,
        )
        _write_exclusive(paths.candidate_report, pretty_json_bytes(report), root=paths.root)
        validate_recovery_report(report)
        paths.marker.unlink()
        _fsync_directory(paths.candidate)
        _rename_directory_no_replace(paths.candidate, paths.final)
        evidence = _build_evidence(report, paths.final_report, root=paths.root)
        _write_no_clobber(paths.evidence, pretty_json_bytes(evidence), root=paths.root)
        _verify_final(paths, require_evidence=True)
    except BaseException:
        raise
    return _summary(
        action="run", source_read=True, full_verified=True,
        evidence_path=paths.evidence, root=paths.root,
    )


def _finalize_evidence(paths: RecoveryPaths) -> RecoverySummary:
    report, evidence = _verify_final(paths, require_evidence=False)
    if evidence is not None:
        return _summary(
            action="skip", source_read=True, full_verified=False,
            evidence_path=paths.evidence, root=paths.root,
        )
    value = _build_evidence(report, paths.final_report, root=paths.root)
    _write_no_clobber(paths.evidence, pretty_json_bytes(value), root=paths.root)
    _verify_final(paths, require_evidence=True)
    return _summary(
        action="finalize_evidence", source_read=True, full_verified=False,
        evidence_path=paths.evidence, root=paths.root,
    )


def run_production_recovery() -> RecoverySummary:
    paths = RecoveryPaths.production()
    action = inspect_recovery_state(paths)
    if action == "start":
        _contract_header_only()
        context = RecoveryContext(
            execution=_capture_execution(require_clean=True),
            contract_file_sha256=EXPECTED_CONTRACT_FILE_SHA256,
            failure_evidence_file_sha256=contract.FAILURE_EVIDENCE_SHA256,
        )
        return _start_production_recovery(context)
    if action == "finalize_evidence":
        return _finalize_evidence(paths)
    _verify_final(paths, require_evidence=True)
    return _summary(
        action="skip", source_read=True, full_verified=False,
        evidence_path=paths.evidence, root=paths.root,
    )


def verify_production_recovery() -> RecoverySummary:
    paths = RecoveryPaths.production()
    if inspect_recovery_state(paths) != "skip":
        raise ToolFailBenchRecoveryError("complete recovery is required")
    _verify_final(paths, require_evidence=True)
    return _summary(
        action="verified", source_read=True, full_verified=False,
        evidence_path=paths.evidence, root=paths.root,
    )


def run_fixture_transaction(
    paths: RecoveryPaths,
    *, operation: Callable[[], Mapping[str, Any]],
) -> RecoverySummary:
    if paths == RecoveryPaths.production():
        raise ToolFailBenchRecoveryError("fixture transaction cannot use production paths")
    action = inspect_recovery_state(paths)
    if action != "start":
        raise ToolFailBenchRecoveryError("fixture must start from absent output")
    execution = {
        "execution_commit": "1" * 40,
        "execution_tree": "2" * 40,
        "files": {relative: {"file_sha256": "3" * 64, "size_bytes": 1} for relative in RUNNER_RELATIVE_PATHS},
        "files_sha256": "4" * 64,
        "preregistration_commit": PREREGISTRATION_COMMIT,
        "preregistration_tree": PREREGISTRATION_TREE,
        "tracked_worktree_clean_before_attempt": True,
    }
    context = RecoveryContext(
        execution=execution,
        contract_file_sha256=EXPECTED_CONTRACT_FILE_SHA256,
        failure_evidence_file_sha256=contract.FAILURE_EVIDENCE_SHA256,
    )
    marker, _ = _begin_attempt(paths, context)
    verification = operation()
    return RecoverySummary(
        action="fixture-marker-armed",
        source_candidate_read=bool(verification),
        full_candidate_verified=False,
        generation_performed=False,
        feature_forward_performed=False,
        prediction_or_metric_computed=False,
        probe_fit_or_refit_performed=False,
        tool_execution_performed=False,
        evidence_file_sha256=None,
        evidence_semantic_sha256=marker["semantic_sha256"],
    )
