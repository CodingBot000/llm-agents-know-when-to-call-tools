"""Pinned acquisition, provenance, and artifact checks for When2Tool."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Mapping

from agent_tool_reliability.datasets.when2tool import (
    CANONICALIZATION_NAME,
    DIFFICULTY_ORDER,
    EXPECTED_ARROW_SCHEMA,
    JSON_STRING_COLUMNS,
    When2ToolTask,
    canonical_json_bytes,
    load_tasks_from_parquet,
    select_calculator_smoke,
    sha256_bytes,
    strict_json_loads,
    task_sha256,
)


MANIFEST_VERSION = 1
PROCESSED_RELATIVE_PATH = (
    "data/processed/when2tool/calculator_train_12.project-json-v1.json"
)
NOTICE_RELATIVE_PATH = "data/notices/WHEN2TOOL_DATASET.md"
_FULL_REVISION = re.compile(r"[0-9a-f]{40}")
_LICENSE_NAMES = {
    "LICENSE",
    "LICENCE",
    "NOTICE",
    "COPYING",
    "COPYRIGHT",
    "AUTHORS",
}


class DatasetPreparationError(RuntimeError):
    """Base error for download, provenance, and artifact preparation."""


class RemoteMetadataError(DatasetPreparationError):
    """The Hub metadata does not match the pinned source contract."""


class SourceIntegrityError(DatasetPreparationError):
    """A downloaded local file has an unexpected path, size, or digest."""


class LicenseValidationError(DatasetPreparationError):
    """The pinned dataset card no longer contains the expected declaration."""


class ManifestMismatchError(DatasetPreparationError):
    """The tracked manifest does not equal the freshly derived manifest."""


@dataclass(frozen=True, slots=True)
class SourceFileSpec:
    path: str
    size_bytes: int
    sha256: str
    git_blob_sha1: str
    lfs_sha256: str | None

    @property
    def storage(self) -> str:
        return "git-lfs" if self.lfs_sha256 is not None else "git"


@dataclass(frozen=True, slots=True)
class DatasetSourceSpec:
    repo_id: str
    repo_type: str
    revision: str
    config: str
    split: str
    files: tuple[SourceFileSpec, ...]
    expected_tree_files: int
    expected_rows: int
    expected_calculator_per_difficulty: int
    selected_per_difficulty: int
    declared_license: str
    standalone_license_file_present: bool
    copyright_notice_present: bool

    def file(self, path: str) -> SourceFileSpec:
        for file_spec in self.files:
            if file_spec.path == path:
                return file_spec
        raise KeyError(path)


@dataclass(frozen=True, slots=True)
class ProjectPolicySpec:
    notice_relative_path: str
    notice_size_bytes: int
    notice_sha256: str
    upstream_row_tracking_policy: str


DEFAULT_SOURCE = DatasetSourceSpec(
    repo_id="cesun/When2Tool",
    repo_type="dataset",
    revision="4a6d05f2ac8fc366c9fe5760c395ebe0f0320537",
    config="single_hop",
    split="train",
    files=(
        SourceFileSpec(
            path="README.md",
            size_bytes=2_970,
            sha256="35e3e855bd70287180efcaaeb42c022189d8b99086333da718bee22f46c2ec23",
            git_blob_sha1="3a75827253aeb4f7f7303e97f1cd840d0c5de93d",
            lfs_sha256=None,
        ),
        SourceFileSpec(
            path="single_hop/train-00000-of-00001.parquet",
            size_bytes=275_249,
            sha256="9ef525737e47b02f7f94badcd9b7a64d30e0387b3406fe127091d01d81c7d430",
            git_blob_sha1="51c39f21c47efddebaa82b3ee082a1afed93d8ee",
            lfs_sha256="9ef525737e47b02f7f94badcd9b7a64d30e0387b3406fe127091d01d81c7d430",
        ),
    ),
    expected_tree_files=6,
    expected_rows=900,
    expected_calculator_per_difficulty=20,
    selected_per_difficulty=4,
    declared_license="mit",
    standalone_license_file_present=False,
    copyright_notice_present=False,
)

DEFAULT_PROJECT_POLICY = ProjectPolicySpec(
    notice_relative_path=NOTICE_RELATIVE_PATH,
    notice_size_bytes=1_408,
    notice_sha256="aa740c780f0c08f81eabf593798fa30b38639cdd142b91f45f172c578951889b",
    upstream_row_tracking_policy="forbidden",
)


@dataclass(frozen=True, slots=True)
class VerifiedSource:
    source: DatasetSourceSpec
    file_paths: Mapping[str, Path]
    remote_metadata_verified: bool

    @property
    def card_path(self) -> Path:
        return self.file_paths["README.md"]

    @property
    def train_path(self) -> Path:
        return self.file_paths["single_hop/train-00000-of-00001.parquet"]


@dataclass(frozen=True, slots=True)
class PreparedDataset:
    manifest: Mapping[str, Any]
    selected_tasks: tuple[When2ToolTask, ...]
    processed_bytes: bytes


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_remote_metadata(info: Any, source: DatasetSourceSpec) -> None:
    """Fail unless Hub metadata resolves to the exact immutable source."""

    _validate_source_spec(source)
    if getattr(info, "id", None) != source.repo_id:
        raise RemoteMetadataError(
            f"repo mismatch: expected={source.repo_id}, observed={getattr(info, 'id', None)}"
        )
    if getattr(info, "sha", None) != source.revision:
        raise RemoteMetadataError(
            "resolved revision mismatch: "
            f"expected={source.revision}, observed={getattr(info, 'sha', None)}"
        )

    siblings = tuple(getattr(info, "siblings", ()) or ())
    if len(siblings) != source.expected_tree_files:
        raise RemoteMetadataError(
            f"tree file count mismatch: expected={source.expected_tree_files}, "
            f"observed={len(siblings)}"
        )
    by_name = {getattr(sibling, "rfilename", ""): sibling for sibling in siblings}

    for file_spec in source.files:
        sibling = by_name.get(file_spec.path)
        if sibling is None:
            raise RemoteMetadataError(f"required source file missing: {file_spec.path}")
        if getattr(sibling, "size", None) != file_spec.size_bytes:
            raise RemoteMetadataError(
                f"remote size mismatch for {file_spec.path}: "
                f"expected={file_spec.size_bytes}, observed={getattr(sibling, 'size', None)}"
            )
        if getattr(sibling, "blob_id", None) != file_spec.git_blob_sha1:
            raise RemoteMetadataError(
                f"Git blob mismatch for {file_spec.path}: "
                f"expected={file_spec.git_blob_sha1}, "
                f"observed={getattr(sibling, 'blob_id', None)}"
            )

        lfs = getattr(sibling, "lfs", None)
        if file_spec.lfs_sha256 is None:
            if lfs is not None:
                raise RemoteMetadataError(f"unexpected LFS metadata for {file_spec.path}")
        elif lfs is None or getattr(lfs, "sha256", None) != file_spec.lfs_sha256:
            raise RemoteMetadataError(
                f"LFS digest mismatch for {file_spec.path}: "
                f"expected={file_spec.lfs_sha256}, "
                f"observed={getattr(lfs, 'sha256', None)}"
            )

    observed_license_files = sorted(
        name for name in by_name if _is_license_notice_path(name)
    )
    observed_license_present = bool(observed_license_files)
    if observed_license_present != source.standalone_license_file_present:
        raise RemoteMetadataError(
            "standalone license-file observation changed: "
            f"expected={source.standalone_license_file_present}, "
            f"observed={observed_license_files}"
        )

    card_data = getattr(info, "card_data", None)
    observed_license = getattr(card_data, "license", None)
    if observed_license != source.declared_license:
        raise RemoteMetadataError(
            f"card license mismatch: expected={source.declared_license}, "
            f"observed={observed_license}"
        )


def download_verified_source(
    cache_dir: Path,
    *,
    source: DatasetSourceSpec = DEFAULT_SOURCE,
    offline: bool = False,
    api: Any | None = None,
    file_downloader: Callable[..., str] | None = None,
) -> VerifiedSource:
    """Fetch only the card and train shard, then verify their bytes."""

    _validate_source_spec(source)

    if not offline:
        if api is None:
            from huggingface_hub import HfApi

            api = HfApi()
        try:
            info = api.dataset_info(
                source.repo_id,
                revision=source.revision,
                files_metadata=True,
                token=False,
            )
        except Exception as error:
            raise RemoteMetadataError(f"failed to read pinned Hub metadata: {error}") from error
        validate_remote_metadata(info, source)

    if file_downloader is None:
        from huggingface_hub import hf_hub_download

        file_downloader = hf_hub_download

    file_paths: dict[str, Path] = {}
    for file_spec in source.files:
        try:
            downloaded = file_downloader(
                repo_id=source.repo_id,
                filename=file_spec.path,
                repo_type=source.repo_type,
                revision=source.revision,
                cache_dir=str(cache_dir),
                local_files_only=offline,
                token=False,
            )
        except Exception as error:
            mode = "offline cache" if offline else "Hub"
            raise SourceIntegrityError(
                f"failed to resolve {file_spec.path} from {mode}: {error}"
            ) from error
        file_paths[file_spec.path] = Path(downloaded)

    return verify_local_source(
        file_paths,
        source=source,
        remote_metadata_verified=not offline,
    )


def verify_local_source(
    file_paths: Mapping[str, Path],
    *,
    source: DatasetSourceSpec = DEFAULT_SOURCE,
    remote_metadata_verified: bool = False,
) -> VerifiedSource:
    """Verify exact source bytes and the card's pinned license declaration."""

    _validate_source_spec(source)
    expected_paths = {file_spec.path for file_spec in source.files}
    if set(file_paths) != expected_paths:
        raise SourceIntegrityError(
            f"source path set mismatch: expected={sorted(expected_paths)}, "
            f"observed={sorted(file_paths)}"
        )

    normalized_paths: dict[str, Path] = {}
    for file_spec in source.files:
        path = Path(file_paths[file_spec.path])
        if not path.is_file():
            raise SourceIntegrityError(f"source file does not exist: {path}")
        observed_size = path.stat().st_size
        if observed_size != file_spec.size_bytes:
            raise SourceIntegrityError(
                f"local size mismatch for {file_spec.path}: "
                f"expected={file_spec.size_bytes}, observed={observed_size}"
            )
        observed_sha256 = sha256_file(path)
        if observed_sha256 != file_spec.sha256:
            raise SourceIntegrityError(
                f"local SHA-256 mismatch for {file_spec.path}: "
                f"expected={file_spec.sha256}, observed={observed_sha256}"
            )
        normalized_paths[file_spec.path] = path

    _validate_card_license(
        normalized_paths["README.md"],
        expected=source.declared_license,
    )
    return VerifiedSource(
        source=source,
        file_paths=normalized_paths,
        remote_metadata_verified=remote_metadata_verified,
    )


def verify_project_notice(
    path: Path,
    *,
    policy: ProjectPolicySpec = DEFAULT_PROJECT_POLICY,
) -> None:
    """Verify the tracked notice that explains the redistribution boundary."""

    _validate_project_policy(policy)
    if not path.is_file():
        raise LicenseValidationError(f"project dataset notice is missing: {path}")
    observed_size = path.stat().st_size
    if observed_size != policy.notice_size_bytes:
        raise LicenseValidationError(
            "project dataset notice size mismatch: "
            f"expected={policy.notice_size_bytes}, observed={observed_size}"
        )
    observed_sha256 = sha256_file(path)
    if observed_sha256 != policy.notice_sha256:
        raise LicenseValidationError(
            "project dataset notice SHA-256 mismatch: "
            f"expected={policy.notice_sha256}, observed={observed_sha256}"
        )


def build_prepared_dataset(
    verified: VerifiedSource,
    *,
    policy: ProjectPolicySpec = DEFAULT_PROJECT_POLICY,
) -> PreparedDataset:
    """Derive the typed 12-row selection and its metadata-only manifest."""

    _validate_project_policy(policy)
    source = verified.source
    tasks = load_tasks_from_parquet(
        verified.train_path,
        expected_rows=source.expected_rows,
    )
    selected = select_calculator_smoke(
        tasks,
        expected_per_difficulty=source.expected_calculator_per_difficulty,
        selected_per_difficulty=source.selected_per_difficulty,
    )
    selected_values = [task.to_json_value() for task in selected]
    semantic_bytes = canonical_json_bytes(selected_values)
    processed_bytes = semantic_bytes + b"\n"

    selected_rows = [
        {
            "id": task.id,
            "difficulty": task.difficulty,
            "semantic_sha256": task_sha256(task),
        }
        for task in selected
    ]
    difficulty_available = {
        difficulty: source.expected_calculator_per_difficulty
        for difficulty in DIFFICULTY_ORDER
    }

    manifest: dict[str, Any] = {
        "manifest_version": MANIFEST_VERSION,
        "canonicalization": {
            "name": CANONICALIZATION_NAME,
            "encoding": "UTF-8",
            "json_options": {
                "allow_nan": False,
                "ensure_ascii": False,
                "separators": [",", ":"],
                "sort_keys": True,
                "unicode_normalization": "none",
            },
        },
        "source": {
            "repo_id": source.repo_id,
            "repo_type": source.repo_type,
            "revision": source.revision,
            "resolved_revision": source.revision,
            "config": source.config,
            "split": source.split,
            "files": [
                {
                    "path": file_spec.path,
                    "storage": file_spec.storage,
                    "size_bytes": file_spec.size_bytes,
                    "sha256": file_spec.sha256,
                    "git_blob_sha1": file_spec.git_blob_sha1,
                    "lfs_sha256": file_spec.lfs_sha256,
                }
                for file_spec in source.files
            ],
        },
        "license": {
            "dataset_card_declaration": source.declared_license,
            "normalized_spdx_id": "MIT",
            "evidence_path": "README.md",
            "standalone_license_file_present": (
                source.standalone_license_file_present
            ),
            "copyright_notice_present": source.copyright_notice_present,
            "upstream_row_tracking_policy": policy.upstream_row_tracking_policy,
            "project_notice": {
                "relative_path": policy.notice_relative_path,
                "size_bytes": policy.notice_size_bytes,
                "sha256": policy.notice_sha256,
            },
        },
        "citation": {
            "title": (
                "LLM Agents Already Know When to Call Tools -- Even Without Reasoning"
            ),
            "authors": [
                "Chung-En Sun",
                "Linbo Liu",
                "Ge Yan",
                "Zimo Wang",
                "Tsui-Wei Weng",
            ],
            "arxiv": "2605.09252",
            "year": 2026,
        },
        "schema": {
            "columns": [
                {"name": name, "arrow_type": arrow_type}
                for name, arrow_type in EXPECTED_ARROW_SCHEMA
            ],
            "json_string_columns": list(JSON_STRING_COLUMNS),
            "expected_rows": source.expected_rows,
            "null_values_allowed": False,
            "unique_id_required": True,
        },
        "selection": {
            "algorithm": "calculator-id-sort-first-n-per-difficulty-v1",
            "environment": "CalculatorEnv",
            "difficulty_order": list(DIFFICULTY_ORDER),
            "candidate_count": (
                source.expected_calculator_per_difficulty * len(DIFFICULTY_ORDER)
            ),
            "difficulty_available": difficulty_available,
            "selected_per_difficulty": source.selected_per_difficulty,
            "selected_ids": [task.id for task in selected],
            "selected_rows": selected_rows,
            "semantic_rows_sha256": sha256_bytes(semantic_bytes),
        },
        "processed_artifact": {
            "default_relative_path": PROCESSED_RELATIVE_PATH,
            "format": f"{CANONICALIZATION_NAME}-array-with-terminal-lf",
            "row_count": len(selected),
            "sha256": sha256_bytes(processed_bytes),
            "tracking_policy": policy.upstream_row_tracking_policy,
        },
        "toolchain": {
            "python_compatibility": "==3.11.*",
            "huggingface_hub": metadata.version("huggingface-hub"),
            "pyarrow": metadata.version("pyarrow"),
        },
    }
    return PreparedDataset(
        manifest=manifest,
        selected_tasks=selected,
        processed_bytes=processed_bytes,
    )


def write_manifest_atomic(path: Path, manifest: Mapping[str, Any]) -> None:
    payload = (
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    _write_atomic(path, payload)


def assert_manifest_matches(path: Path, actual: Mapping[str, Any]) -> None:
    if not path.is_file():
        raise ManifestMismatchError(f"tracked manifest is missing: {path}")
    try:
        expected = strict_json_loads(
            path.read_text(encoding="utf-8"),
            context=str(path),
        )
    except Exception as error:
        raise ManifestMismatchError(f"tracked manifest is invalid: {error}") from error
    if expected != actual:
        expected_digest = sha256_bytes(canonical_json_bytes(expected))
        actual_digest = sha256_bytes(canonical_json_bytes(actual))
        raise ManifestMismatchError(
            "tracked manifest differs from the pinned source: "
            f"expected_digest={expected_digest}, actual_digest={actual_digest}"
        )


def prepare_processed_artifact(
    verified: VerifiedSource,
    *,
    manifest_path: Path,
    notice_path: Path,
    processed_path: Path,
    policy: ProjectPolicySpec = DEFAULT_PROJECT_POLICY,
) -> PreparedDataset:
    """Verify the tracked manifest before atomically writing official rows."""

    verify_project_notice(notice_path, policy=policy)
    prepared = build_prepared_dataset(verified, policy=policy)
    assert_manifest_matches(manifest_path, prepared.manifest)
    _write_atomic(processed_path, prepared.processed_bytes)
    return prepared


def verify_prepared_artifact(
    verified: VerifiedSource,
    *,
    manifest_path: Path,
    notice_path: Path,
    processed_path: Path,
    policy: ProjectPolicySpec = DEFAULT_PROJECT_POLICY,
) -> PreparedDataset:
    """Verify source, manifest, and processed bytes without mutating them."""

    verify_project_notice(notice_path, policy=policy)
    prepared = build_prepared_dataset(verified, policy=policy)
    assert_manifest_matches(manifest_path, prepared.manifest)
    if not processed_path.is_file():
        raise SourceIntegrityError(f"processed artifact is missing: {processed_path}")
    observed = processed_path.read_bytes()
    if observed != prepared.processed_bytes:
        raise SourceIntegrityError(
            "processed artifact bytes differ: "
            f"expected={sha256_bytes(prepared.processed_bytes)}, "
            f"observed={sha256_bytes(observed)}"
        )
    return prepared


def _validate_source_spec(source: DatasetSourceSpec) -> None:
    if _FULL_REVISION.fullmatch(source.revision) is None:
        raise SourceIntegrityError(
            f"revision must be a full lowercase 40-character SHA: {source.revision}"
        )
    if source.repo_type != "dataset":
        raise SourceIntegrityError(f"repo_type must be dataset: {source.repo_type}")
    if source.selected_per_difficulty < 1:
        raise SourceIntegrityError("selected_per_difficulty must be positive")


def _validate_project_policy(policy: ProjectPolicySpec) -> None:
    notice_path = PurePosixPath(policy.notice_relative_path)
    if notice_path.is_absolute() or ".." in notice_path.parts:
        raise LicenseValidationError(
            f"project notice path must be repository-relative: {notice_path}"
        )
    if policy.notice_size_bytes < 1:
        raise LicenseValidationError("project notice size must be positive")
    if re.fullmatch(r"[0-9a-f]{64}", policy.notice_sha256) is None:
        raise LicenseValidationError("project notice SHA-256 must be lowercase hex")
    if policy.upstream_row_tracking_policy != "forbidden":
        raise LicenseValidationError(
            "upstream row tracking policy must remain explicitly forbidden"
        )


def _validate_card_license(path: Path, *, expected: str) -> None:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise LicenseValidationError(f"dataset card is not UTF-8: {path}") from error
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise LicenseValidationError("dataset card has no YAML front matter")
    try:
        end = next(
            index for index, line in enumerate(lines[1:], start=1) if line.strip() == "---"
        )
    except StopIteration as error:
        raise LicenseValidationError("dataset card front matter is not closed") from error

    declarations = [
        line.split(":", 1)[1].strip()
        for line in lines[1:end]
        if line.startswith("license:") and ":" in line
    ]
    if declarations != [expected]:
        raise LicenseValidationError(
            f"dataset card license mismatch: expected={[expected]}, "
            f"observed={declarations}"
        )


def _is_license_notice_path(path: str) -> bool:
    name = PurePosixPath(path).name.upper()
    return (
        name in _LICENSE_NAMES
        or any(name.startswith(f"{prefix}.") for prefix in _LICENSE_NAMES)
    )


def _write_atomic(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary.write(payload)
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary_path = Path(temporary.name)
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
