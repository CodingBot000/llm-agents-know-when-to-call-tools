"""Pinned Qwen3 model acquisition and provenance validation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile
from typing import Any, Callable, Mapping


MANIFEST_VERSION = 1
MODEL_MANIFEST_RELATIVE_PATH = "models/manifests/qwen3_1_7b.v1.json"
MODEL_NOTICE_RELATIVE_PATH = "models/notices/QWEN3_1_7B.md"
_FULL_REVISION = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


class ModelProvenanceError(RuntimeError):
    """Base error for model source, license, and manifest validation."""


class RemoteModelMetadataError(ModelProvenanceError):
    """Hub metadata does not match the pinned model source."""


class ModelSourceIntegrityError(ModelProvenanceError):
    """A local model file or embedded contract differs from the pin."""


class ModelLicenseError(ModelProvenanceError):
    """The fixed license or project notice is missing or changed."""


class ModelManifestMismatchError(ModelProvenanceError):
    """The tracked model manifest differs from the verified source."""


@dataclass(frozen=True, slots=True)
class ModelFileSpec:
    path: str
    size_bytes: int
    sha256: str
    git_blob_sha1: str
    lfs_sha256: str | None = None
    lfs_pointer_size: int | None = None
    kind: str = "metadata"

    @property
    def storage(self) -> str:
        return "git-lfs" if self.lfs_sha256 is not None else "git"


@dataclass(frozen=True, slots=True)
class ModelSourceSpec:
    repo_id: str
    repo_type: str
    revision: str
    files: tuple[ModelFileSpec, ...]
    declared_license: str
    library_name: str
    pipeline_tag: str
    tensor_payload_size_bytes: int
    tensor_count: int
    checkpoint_dtype: str
    chat_template_sha256: str
    copyright_notice: str
    card_parameter_label: str
    card_non_embedding_parameter_label: str

    @property
    def total_snapshot_size_bytes(self) -> int:
        return sum(file_spec.size_bytes for file_spec in self.files)

    @property
    def weight_file_size_bytes(self) -> int:
        return sum(
            file_spec.size_bytes
            for file_spec in self.files
            if file_spec.kind == "weight"
        )


@dataclass(frozen=True, slots=True)
class ModelProjectPolicy:
    notice_relative_path: str
    notice_size_bytes: int
    notice_sha256: str
    cached_artifact_tracking_policy: str
    persisted_upstream_text_policy: str


DEFAULT_SOURCE = ModelSourceSpec(
    repo_id="Qwen/Qwen3-1.7B",
    repo_type="model",
    revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    files=(
        ModelFileSpec(
            path=".gitattributes",
            size_bytes=1_570,
            sha256="34448b82c17d60fec9b65b1f093c115ddbaadc04beb1b0140b6bfed2e012a930",
            git_blob_sha1="52373fe24473b1aa44333d318f578ae6bf04b49b",
        ),
        ModelFileSpec(
            path="LICENSE",
            size_bytes=11_343,
            sha256="832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e",
            git_blob_sha1="6634c8cc3133b3848ec74b9f275acaaa1ea618ab",
        ),
        ModelFileSpec(
            path="README.md",
            size_bytes=13_963,
            sha256="257e52c419dac2258852643f18af6c974f21f8c6c1b6f371b6cca6201cf29091",
            git_blob_sha1="88aaef81cfe31bcdfe47203649a69ff12042826a",
        ),
        ModelFileSpec(
            path="config.json",
            size_bytes=726,
            sha256="1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197",
            git_blob_sha1="044a86ecf7cb32238f3fae4184e55d354787edec",
        ),
        ModelFileSpec(
            path="generation_config.json",
            size_bytes=239,
            sha256="2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2",
            git_blob_sha1="20a8a9156fc8c3f25295ca067f61fdf120d517c5",
        ),
        ModelFileSpec(
            path="merges.txt",
            size_bytes=1_671_853,
            sha256="8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
            git_blob_sha1="31349551d90c7606f325fe0f11bbb8bd5fa0d7c7",
            kind="tokenizer",
        ),
        ModelFileSpec(
            path="model-00001-of-00002.safetensors",
            size_bytes=3_441_185_608,
            sha256="169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
            git_blob_sha1="1414f1bda72e17b63551d847c05c68e3396ba717",
            lfs_sha256="169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5",
            lfs_pointer_size=135,
            kind="weight",
        ),
        ModelFileSpec(
            path="model-00002-of-00002.safetensors",
            size_bytes=622_329_984,
            sha256="912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9",
            git_blob_sha1="4aab3b30a4b8c6c1d0437a2576e0bea08507f12c",
            lfs_sha256="912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9",
            lfs_pointer_size=134,
            kind="weight",
        ),
        ModelFileSpec(
            path="model.safetensors.index.json",
            size_bytes=25_605,
            sha256="0d660e94b165eb912669a5249dff44b83188c4777a07ddb9611fb78d91b0578d",
            git_blob_sha1="986d7db875b47d21f68530f6baac038f1b297b39",
        ),
        ModelFileSpec(
            path="tokenizer.json",
            size_bytes=11_422_654,
            sha256="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
            git_blob_sha1="cd71f61a15a522601badb3dc960d800d9cb3766c",
            lfs_sha256="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
            lfs_pointer_size=133,
            kind="tokenizer",
        ),
        ModelFileSpec(
            path="tokenizer_config.json",
            size_bytes=9_732,
            sha256="d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
            git_blob_sha1="417d038a63fa3de29cfde265caedae14d1a58d92",
            kind="tokenizer",
        ),
        ModelFileSpec(
            path="vocab.json",
            size_bytes=2_776_833,
            sha256="ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
            git_blob_sha1="4783fe10ac3adce15ac8f358ef5462739852c569",
            kind="tokenizer",
        ),
    ),
    declared_license="apache-2.0",
    library_name="transformers",
    pipeline_tag="text-generation",
    tensor_payload_size_bytes=4_063_479_808,
    tensor_count=311,
    checkpoint_dtype="bfloat16",
    chat_template_sha256=(
        "a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8"
    ),
    copyright_notice="Copyright 2024 Alibaba Cloud",
    card_parameter_label="1.7B",
    card_non_embedding_parameter_label="1.4B",
)


DEFAULT_PROJECT_POLICY = ModelProjectPolicy(
    notice_relative_path=MODEL_NOTICE_RELATIVE_PATH,
    notice_size_bytes=1_560,
    notice_sha256="6898bc32a928d5a54d96ebbb906f90a7e9aeccf675403ed1aaf63f17686fd4c6",
    cached_artifact_tracking_policy="forbidden",
    persisted_upstream_text_policy="forbidden",
)


@dataclass(frozen=True, slots=True)
class VerifiedModelSnapshot:
    source: ModelSourceSpec
    file_paths: Mapping[str, Path]
    snapshot_path: Path
    remote_metadata_verified: bool


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    try:
        rendered = json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ModelSourceIntegrityError(
            f"value is not canonical JSON: {error}"
        ) from error
    return rendered.encode("utf-8")


def load_strict_json(path: Path) -> Any:
    """Read UTF-8 JSON while rejecting duplicate keys and non-finite values."""

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        decoded: dict[str, Any] = {}
        for key, value in pairs:
            if key in decoded:
                raise ValueError(f"duplicate object key: {key}")
            decoded[key] = value
        return decoded

    def reject_constant(value: str) -> Any:
        raise ValueError(f"non-finite constant: {value}")

    def finite_float(raw: str) -> float:
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"non-finite float: {raw}")
        return value

    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_constant,
            parse_float=finite_float,
        )
    except (OSError, UnicodeError, TypeError, ValueError) as error:
        raise ModelSourceIntegrityError(f"invalid JSON file {path}: {error}") from error


def validate_remote_model_metadata(info: Any, source: ModelSourceSpec) -> None:
    """Require the exact immutable model tree before downloading files."""

    _validate_source_spec(source)
    if getattr(info, "id", None) != source.repo_id:
        raise RemoteModelMetadataError(
            f"repo mismatch: expected={source.repo_id}, observed={getattr(info, 'id', None)}"
        )
    if getattr(info, "sha", None) != source.revision:
        raise RemoteModelMetadataError(
            "resolved revision mismatch: "
            f"expected={source.revision}, observed={getattr(info, 'sha', None)}"
        )
    if bool(getattr(info, "private", False)):
        raise RemoteModelMetadataError("pinned model unexpectedly became private")
    if getattr(info, "gated", False) not in (False, None):
        raise RemoteModelMetadataError("pinned model unexpectedly became gated")
    if bool(getattr(info, "disabled", False)):
        raise RemoteModelMetadataError("pinned model is disabled")
    if getattr(info, "library_name", None) != source.library_name:
        raise RemoteModelMetadataError(
            f"library mismatch: expected={source.library_name}, "
            f"observed={getattr(info, 'library_name', None)}"
        )
    if getattr(info, "pipeline_tag", None) != source.pipeline_tag:
        raise RemoteModelMetadataError(
            f"pipeline mismatch: expected={source.pipeline_tag}, "
            f"observed={getattr(info, 'pipeline_tag', None)}"
        )

    siblings = tuple(getattr(info, "siblings", ()) or ())
    by_name = {getattr(sibling, "rfilename", ""): sibling for sibling in siblings}
    expected_paths = {file_spec.path for file_spec in source.files}
    if set(by_name) != expected_paths or len(siblings) != len(expected_paths):
        raise RemoteModelMetadataError(
            "remote tree mismatch: "
            f"missing={sorted(expected_paths - set(by_name))}, "
            f"extra={sorted(set(by_name) - expected_paths)}"
        )

    for file_spec in source.files:
        sibling = by_name[file_spec.path]
        if getattr(sibling, "size", None) != file_spec.size_bytes:
            raise RemoteModelMetadataError(
                f"remote size mismatch for {file_spec.path}: "
                f"expected={file_spec.size_bytes}, observed={getattr(sibling, 'size', None)}"
            )
        if getattr(sibling, "blob_id", None) != file_spec.git_blob_sha1:
            raise RemoteModelMetadataError(
                f"Git blob mismatch for {file_spec.path}: "
                f"expected={file_spec.git_blob_sha1}, "
                f"observed={getattr(sibling, 'blob_id', None)}"
            )
        lfs = getattr(sibling, "lfs", None)
        if file_spec.lfs_sha256 is None:
            if lfs is not None:
                raise RemoteModelMetadataError(
                    f"unexpected LFS metadata for {file_spec.path}"
                )
        else:
            if lfs is None:
                raise RemoteModelMetadataError(
                    f"missing LFS metadata for {file_spec.path}"
                )
            observed_lfs = (
                getattr(lfs, "sha256", None),
                getattr(lfs, "size", None),
                getattr(lfs, "pointer_size", None),
            )
            expected_lfs = (
                file_spec.lfs_sha256,
                file_spec.size_bytes,
                file_spec.lfs_pointer_size,
            )
            if observed_lfs != expected_lfs:
                raise RemoteModelMetadataError(
                    f"LFS metadata mismatch for {file_spec.path}: "
                    f"expected={expected_lfs}, observed={observed_lfs}"
                )

    card_data = getattr(info, "card_data", None)
    observed_license = getattr(card_data, "license", None)
    if observed_license != source.declared_license:
        raise RemoteModelMetadataError(
            f"card license mismatch: expected={source.declared_license}, "
            f"observed={observed_license}"
        )


def inspect_remote_model(
    *, source: ModelSourceSpec = DEFAULT_SOURCE, api: Any | None = None
) -> Any:
    """Fetch and validate metadata only; no repository files are downloaded."""

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    try:
        info = api.model_info(
            source.repo_id,
            revision=source.revision,
            files_metadata=True,
            token=False,
        )
    except Exception as error:
        raise RemoteModelMetadataError(
            f"failed to read pinned Hub metadata: {error}"
        ) from error
    validate_remote_model_metadata(info, source)
    return info


def download_verified_model(
    cache_dir: Path,
    *,
    source: ModelSourceSpec = DEFAULT_SOURCE,
    offline: bool = False,
    api: Any | None = None,
    file_downloader: Callable[..., str] | None = None,
) -> VerifiedModelSnapshot:
    """Resolve every pinned file through the Hub cache and verify its bytes."""

    _validate_source_spec(source)
    if not offline:
        inspect_remote_model(source=source, api=api)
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
            raise ModelSourceIntegrityError(
                f"failed to resolve {file_spec.path} from {mode}: {error}"
            ) from error
        file_paths[file_spec.path] = Path(downloaded)

    return verify_local_model(
        file_paths,
        source=source,
        remote_metadata_verified=not offline,
    )


def verify_local_model(
    file_paths: Mapping[str, Path],
    *,
    source: ModelSourceSpec = DEFAULT_SOURCE,
    remote_metadata_verified: bool = False,
) -> VerifiedModelSnapshot:
    """Verify all local bytes and embedded model/tokenizer/license contracts."""

    _validate_source_spec(source)
    expected_paths = {file_spec.path for file_spec in source.files}
    if set(file_paths) != expected_paths:
        raise ModelSourceIntegrityError(
            f"model path set mismatch: expected={sorted(expected_paths)}, "
            f"observed={sorted(file_paths)}"
        )

    normalized: dict[str, Path] = {}
    parents: set[Path] = set()
    for file_spec in source.files:
        path = Path(file_paths[file_spec.path])
        if not path.is_file():
            raise ModelSourceIntegrityError(f"model file does not exist: {path}")
        if path.stat().st_size != file_spec.size_bytes:
            raise ModelSourceIntegrityError(
                f"local size mismatch for {file_spec.path}: "
                f"expected={file_spec.size_bytes}, observed={path.stat().st_size}"
            )
        observed_sha = sha256_file(path)
        if observed_sha != file_spec.sha256:
            raise ModelSourceIntegrityError(
                f"local SHA-256 mismatch for {file_spec.path}: "
                f"expected={file_spec.sha256}, observed={observed_sha}"
            )
        normalized[file_spec.path] = path
        parents.add(path.parent)

    if len(parents) != 1:
        raise ModelSourceIntegrityError(
            f"model files do not share one snapshot directory: {sorted(map(str, parents))}"
        )
    snapshot_path = next(iter(parents))

    _validate_model_card(normalized["README.md"], source)
    _validate_license(normalized["LICENSE"], source)
    _validate_config(normalized["config.json"], source)
    _validate_generation_config(normalized["generation_config.json"])
    _validate_tokenizer_config(normalized["tokenizer_config.json"], source)
    weight_map = _validate_weight_index(
        normalized["model.safetensors.index.json"], source
    )
    _validate_safetensors_headers(normalized, source, weight_map)

    return VerifiedModelSnapshot(
        source=source,
        file_paths=normalized,
        snapshot_path=snapshot_path,
        remote_metadata_verified=remote_metadata_verified,
    )


def verify_model_project_notice(
    path: Path, *, policy: ModelProjectPolicy = DEFAULT_PROJECT_POLICY
) -> None:
    _validate_project_policy(policy)
    if not path.is_file():
        raise ModelLicenseError(f"project model notice is missing: {path}")
    observed_size = path.stat().st_size
    observed_sha = sha256_file(path)
    if observed_size != policy.notice_size_bytes or observed_sha != policy.notice_sha256:
        raise ModelLicenseError(
            "project model notice differs: "
            f"expected_size={policy.notice_size_bytes}, observed_size={observed_size}, "
            f"expected_sha256={policy.notice_sha256}, observed_sha256={observed_sha}"
        )


def build_model_manifest(
    verified: VerifiedModelSnapshot,
    *,
    policy: ModelProjectPolicy = DEFAULT_PROJECT_POLICY,
) -> dict[str, Any]:
    """Build the metadata-only tracked manifest for the fixed model snapshot."""

    _validate_project_policy(policy)
    source = verified.source
    return {
        "manifest_version": MANIFEST_VERSION,
        "source": {
            "repo_id": source.repo_id,
            "repo_type": source.repo_type,
            "revision": source.revision,
            "resolved_revision": source.revision,
            "expected_tree_files": len(source.files),
            "total_snapshot_size_bytes": source.total_snapshot_size_bytes,
            "files": [
                {
                    "path": file_spec.path,
                    "kind": file_spec.kind,
                    "storage": file_spec.storage,
                    "size_bytes": file_spec.size_bytes,
                    "sha256": file_spec.sha256,
                    "git_blob_sha1": file_spec.git_blob_sha1,
                    "lfs_sha256": file_spec.lfs_sha256,
                    "lfs_pointer_size": file_spec.lfs_pointer_size,
                }
                for file_spec in source.files
            ],
        },
        "license": {
            "model_card_declaration": source.declared_license,
            "normalized_spdx_id": "Apache-2.0",
            "fixed_license_path": "LICENSE",
            "fixed_license_sha256": source_file(source, "LICENSE").sha256,
            "fixed_license_size_bytes": source_file(source, "LICENSE").size_bytes,
            "copyright_notice": source.copyright_notice,
            "standalone_notice_file_present": False,
            "redistribution_requires_license_preservation": True,
            "project_notice": {
                "relative_path": policy.notice_relative_path,
                "size_bytes": policy.notice_size_bytes,
                "sha256": policy.notice_sha256,
            },
        },
        "model": {
            "architecture": "Qwen3ForCausalLM",
            "model_type": "qwen3",
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 151936,
            "max_position_embeddings": 40960,
            "card_context_length": 32768,
            "tie_word_embeddings": True,
            "checkpoint_dtype": source.checkpoint_dtype,
            "card_parameter_label": source.card_parameter_label,
            "card_non_embedding_parameter_label": (
                source.card_non_embedding_parameter_label
            ),
        },
        "weights": {
            "format": "safetensors",
            "index_path": "model.safetensors.index.json",
            "index_sha256": source_file(
                source, "model.safetensors.index.json"
            ).sha256,
            "shard_paths": [
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
            ],
            "shard_file_size_bytes": source.weight_file_size_bytes,
            "tensor_payload_size_bytes": source.tensor_payload_size_bytes,
            "tensor_count": source.tensor_count,
            "stored_element_count_from_checkpoint_payload": (
                source.tensor_payload_size_bytes
                // _checkpoint_bytes_per_element(source.checkpoint_dtype)
            ),
            "stored_element_count_is_not_unique_runtime_parameters": True,
        },
        "tokenizer": {
            "source_tokenizer_class": "Qwen2Tokenizer",
            "tokenizer_json_format": "BPE",
            "base_vocab_size": 151643,
            "added_token_count": 26,
            "embedded_chat_template": True,
            "standalone_chat_template_file_present": False,
            "chat_template_sha256": source.chat_template_sha256,
            "bos_token": None,
            "eos_token": "<|im_end|>",
            "pad_token": "<|endoftext|>",
        },
        "security_and_tracking": {
            "trust_remote_code": False,
            "use_safetensors": True,
            "remote_python_files_present": False,
            "pickle_weight_files_present": False,
            "cached_artifact_tracking_policy": (
                policy.cached_artifact_tracking_policy
            ),
            "persisted_upstream_text_policy": (
                policy.persisted_upstream_text_policy
            ),
            "hub_scan_status_is_not_an_artifact_guarantee": True,
        },
        "toolchain": {
            "python_compatibility": "==3.11.*",
            "huggingface_hub": metadata.version("huggingface-hub"),
            "safetensors": metadata.version("safetensors"),
            "torch": metadata.version("torch"),
            "transformers": metadata.version("transformers"),
        },
    }


def write_json_atomic(path: Path, value: Mapping[str, Any]) -> None:
    payload = (
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")
    write_bytes_atomic(path, payload)


def write_bytes_atomic(path: Path, payload: bytes) -> None:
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


def assert_model_manifest_matches(
    path: Path, actual: Mapping[str, Any]
) -> None:
    if not path.is_file():
        raise ModelManifestMismatchError(f"tracked model manifest is missing: {path}")
    try:
        expected = load_strict_json(path)
    except ModelSourceIntegrityError as error:
        raise ModelManifestMismatchError(
            f"tracked model manifest is invalid: {error}"
        ) from error
    if expected != actual:
        raise ModelManifestMismatchError(
            "tracked model manifest differs from verified source: "
            f"expected_digest={sha256_bytes(canonical_json_bytes(expected))}, "
            f"actual_digest={sha256_bytes(canonical_json_bytes(actual))}"
        )


def source_file(source: ModelSourceSpec, path: str) -> ModelFileSpec:
    for file_spec in source.files:
        if file_spec.path == path:
            return file_spec
    raise KeyError(path)


def _validate_source_spec(source: ModelSourceSpec) -> None:
    if _FULL_REVISION.fullmatch(source.revision) is None:
        raise ModelSourceIntegrityError(
            f"revision must be a full lowercase 40-character SHA: {source.revision}"
        )
    if source.repo_type != "model":
        raise ModelSourceIntegrityError(f"repo_type must be model: {source.repo_type}")
    if _SHA256.fullmatch(source.chat_template_sha256) is None:
        raise ModelSourceIntegrityError("chat-template SHA-256 is invalid")
    if not source.copyright_notice:
        raise ModelSourceIntegrityError("model copyright notice is empty")
    paths = [file_spec.path for file_spec in source.files]
    if len(paths) != len(set(paths)):
        raise ModelSourceIntegrityError("model source contains duplicate paths")
    for file_spec in source.files:
        path = PurePosixPath(file_spec.path)
        if path.is_absolute() or ".." in path.parts or len(path.parts) != 1:
            raise ModelSourceIntegrityError(
                f"model source path must be one safe repository-root file: {path}"
            )
        if file_spec.size_bytes < 1 or _SHA256.fullmatch(file_spec.sha256) is None:
            raise ModelSourceIntegrityError(
                f"invalid size or SHA-256 for {file_spec.path}"
            )
        if re.fullmatch(r"[0-9a-f]{40}", file_spec.git_blob_sha1) is None:
            raise ModelSourceIntegrityError(
                f"invalid Git blob SHA-1 for {file_spec.path}"
            )
        if file_spec.lfs_sha256 is None:
            if file_spec.lfs_pointer_size is not None:
                raise ModelSourceIntegrityError(
                    f"LFS pointer without LFS digest for {file_spec.path}"
                )
        elif (
            _SHA256.fullmatch(file_spec.lfs_sha256) is None
            or file_spec.lfs_pointer_size is None
            or file_spec.sha256 != file_spec.lfs_sha256
        ):
            raise ModelSourceIntegrityError(
                f"invalid LFS contract for {file_spec.path}"
            )
    forbidden_suffixes = (".py", ".bin", ".pt", ".pth", ".pkl", ".pickle")
    unsafe = [path for path in paths if path.lower().endswith(forbidden_suffixes)]
    if unsafe:
        raise ModelSourceIntegrityError(f"unsafe remote-code/pickle paths: {unsafe}")


def _validate_project_policy(policy: ModelProjectPolicy) -> None:
    path = PurePosixPath(policy.notice_relative_path)
    if path.is_absolute() or ".." in path.parts:
        raise ModelLicenseError(f"project notice path must be relative: {path}")
    if policy.notice_size_bytes < 1 or _SHA256.fullmatch(policy.notice_sha256) is None:
        raise ModelLicenseError("project notice size or SHA-256 is invalid")
    if policy.cached_artifact_tracking_policy != "forbidden":
        raise ModelLicenseError("cached model tracking policy must be forbidden")
    if policy.persisted_upstream_text_policy != "forbidden":
        raise ModelLicenseError("persisted upstream text policy must be forbidden")


def _validate_model_card(path: Path, source: ModelSourceSpec) -> None:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except UnicodeError as error:
        raise ModelLicenseError(f"model card is not UTF-8: {path}") from error
    if not lines or lines[0].strip() != "---":
        raise ModelLicenseError("model card has no YAML front matter")
    try:
        end = next(
            index for index, line in enumerate(lines[1:], start=1) if line.strip() == "---"
        )
    except StopIteration as error:
        raise ModelLicenseError("model card front matter is not closed") from error
    declarations = [
        line.split(":", 1)[1].strip()
        for line in lines[1:end]
        if line.startswith("license:") and ":" in line
    ]
    if declarations != [source.declared_license]:
        raise ModelLicenseError(
            f"model card license mismatch: expected={[source.declared_license]}, "
            f"observed={declarations}"
        )


def _validate_license(path: Path, source: ModelSourceSpec) -> None:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeError as error:
        raise ModelLicenseError(f"model LICENSE is not UTF-8: {path}") from error
    required = (
        "Apache License",
        "Version 2.0, January 2004",
        source.copyright_notice,
        "END OF TERMS AND CONDITIONS",
    )
    missing = [marker for marker in required if marker not in text]
    if missing:
        raise ModelLicenseError(f"model LICENSE markers missing: {missing}")


def _validate_config(path: Path, source: ModelSourceSpec) -> None:
    config = load_strict_json(path)
    expected = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "torch_dtype": source.checkpoint_dtype,
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "num_hidden_layers": 28,
        "num_attention_heads": 16,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "max_position_embeddings": 40960,
        "tie_word_embeddings": True,
    }
    observed = {key: config.get(key) for key in expected}
    if observed != expected:
        raise ModelSourceIntegrityError(
            f"model config mismatch: expected={expected}, observed={observed}"
        )
    if "auto_map" in config:
        raise ModelSourceIntegrityError("model config unexpectedly requests remote code")


def _validate_generation_config(path: Path) -> None:
    config = load_strict_json(path)
    expected = {
        "bos_token_id": 151643,
        "do_sample": True,
        "eos_token_id": [151645, 151643],
        "pad_token_id": 151643,
        "temperature": 0.6,
        "top_k": 20,
        "top_p": 0.95,
    }
    observed = {key: config.get(key) for key in expected}
    if observed != expected:
        raise ModelSourceIntegrityError(
            f"generation config mismatch: expected={expected}, observed={observed}"
        )


def _validate_tokenizer_config(path: Path, source: ModelSourceSpec) -> None:
    config = load_strict_json(path)
    template = config.get("chat_template")
    if not isinstance(template, str) or not template:
        raise ModelSourceIntegrityError("tokenizer chat template is missing")
    observed = {
        "tokenizer_class": config.get("tokenizer_class"),
        "bos_token": config.get("bos_token"),
        "eos_token": config.get("eos_token"),
        "pad_token": config.get("pad_token"),
        "chat_template_sha256": sha256_bytes(template.encode("utf-8")),
    }
    expected = {
        "tokenizer_class": "Qwen2Tokenizer",
        "bos_token": None,
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "chat_template_sha256": source.chat_template_sha256,
    }
    if observed != expected:
        raise ModelSourceIntegrityError(
            f"tokenizer config mismatch: expected={expected}, observed={observed}"
        )
    if "auto_map" in config:
        raise ModelSourceIntegrityError(
            "tokenizer config unexpectedly requests remote code"
        )


def _validate_weight_index(
    path: Path, source: ModelSourceSpec
) -> Mapping[str, str]:
    index = load_strict_json(path)
    if set(index) != {"metadata", "weight_map"}:
        raise ModelSourceIntegrityError(
            f"weight index top-level keys changed: {sorted(index)}"
        )
    metadata_value = index["metadata"]
    weight_map = index["weight_map"]
    if not isinstance(metadata_value, dict) or not isinstance(weight_map, dict):
        raise ModelSourceIntegrityError("weight index values have wrong types")
    if metadata_value.get("total_size") != source.tensor_payload_size_bytes:
        raise ModelSourceIntegrityError(
            "weight payload size mismatch: "
            f"expected={source.tensor_payload_size_bytes}, "
            f"observed={metadata_value.get('total_size')}"
        )
    if len(weight_map) != source.tensor_count:
        raise ModelSourceIntegrityError(
            f"tensor count mismatch: expected={source.tensor_count}, "
            f"observed={len(weight_map)}"
        )
    if not all(isinstance(key, str) and isinstance(value, str) for key, value in weight_map.items()):
        raise ModelSourceIntegrityError("weight map must contain string paths")
    expected_shards = {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }
    if set(weight_map.values()) != expected_shards:
        raise ModelSourceIntegrityError(
            f"weight shard set mismatch: {sorted(set(weight_map.values()))}"
        )
    counts = Counter(weight_map.values())
    if counts != Counter(
        {
            "model-00001-of-00002.safetensors": 310,
            "model-00002-of-00002.safetensors": 1,
        }
    ):
        raise ModelSourceIntegrityError(f"weight shard tensor counts changed: {counts}")
    if weight_map.get("lm_head.weight") != "model-00002-of-00002.safetensors":
        raise ModelSourceIntegrityError("lm_head.weight shard mapping changed")
    return weight_map


def _validate_safetensors_headers(
    file_paths: Mapping[str, Path],
    source: ModelSourceSpec,
    weight_map: Mapping[str, str],
) -> None:
    """Inspect tensor metadata without materializing the checkpoint values."""

    from safetensors import safe_open

    expected_dtype = {
        "bfloat16": "BF16",
        "float16": "F16",
        "float32": "F32",
    }.get(source.checkpoint_dtype)
    if expected_dtype is None:
        raise ModelSourceIntegrityError(
            f"unsupported checkpoint dtype contract: {source.checkpoint_dtype}"
        )

    observed_names: set[str] = set()
    shapes: dict[str, tuple[int, ...]] = {}
    total_elements = 0
    for shard_name in sorted(set(weight_map.values())):
        path = file_paths[shard_name]
        try:
            with safe_open(path, framework="pt", device="cpu") as checkpoint:
                if checkpoint.metadata() != {"format": "pt"}:
                    raise ModelSourceIntegrityError(
                        f"unexpected Safetensors metadata in {shard_name}: "
                        f"{checkpoint.metadata()}"
                    )
                for tensor_name in checkpoint.keys():
                    if tensor_name in observed_names:
                        raise ModelSourceIntegrityError(
                            f"duplicate tensor across shards: {tensor_name}"
                        )
                    tensor_slice = checkpoint.get_slice(tensor_name)
                    dtype = tensor_slice.get_dtype()
                    shape = tuple(int(value) for value in tensor_slice.get_shape())
                    if dtype != expected_dtype:
                        raise ModelSourceIntegrityError(
                            f"tensor dtype mismatch for {tensor_name}: "
                            f"expected={expected_dtype}, observed={dtype}"
                        )
                    if not shape or any(value < 1 for value in shape):
                        raise ModelSourceIntegrityError(
                            f"tensor shape is empty or invalid for {tensor_name}: {shape}"
                        )
                    if weight_map.get(tensor_name) != shard_name:
                        raise ModelSourceIntegrityError(
                            f"tensor/index shard mismatch for {tensor_name}"
                        )
                    observed_names.add(tensor_name)
                    shapes[tensor_name] = shape
                    total_elements += math.prod(shape)
        except ModelSourceIntegrityError:
            raise
        except Exception as error:
            raise ModelSourceIntegrityError(
                f"failed to inspect Safetensors header {shard_name}: {error}"
            ) from error

    if observed_names != set(weight_map):
        raise ModelSourceIntegrityError(
            "Safetensors/index tensor names differ: "
            f"missing={sorted(set(weight_map) - observed_names)[:10]}, "
            f"extra={sorted(observed_names - set(weight_map))[:10]}"
        )
    observed_payload = total_elements * _checkpoint_bytes_per_element(
        source.checkpoint_dtype
    )
    if observed_payload != source.tensor_payload_size_bytes:
        raise ModelSourceIntegrityError(
            "tensor payload derived from headers differs: "
            f"expected={source.tensor_payload_size_bytes}, observed={observed_payload}"
        )
    if shapes.get("model.embed_tokens.weight") != shapes.get("lm_head.weight"):
        raise ModelSourceIntegrityError(
            "serialized input/output embedding shapes are not equal"
        )
    if source.repo_id == DEFAULT_SOURCE.repo_id and shapes.get(
        "model.embed_tokens.weight"
    ) != (151936, 2048):
        raise ModelSourceIntegrityError(
            "Qwen3-1.7B serialized embedding shape changed"
        )


def _checkpoint_bytes_per_element(dtype: str) -> int:
    sizes = {"bfloat16": 2, "float16": 2, "float32": 4}
    try:
        return sizes[dtype]
    except KeyError as error:
        raise ModelSourceIntegrityError(
            f"unsupported checkpoint dtype size: {dtype}"
        ) from error
