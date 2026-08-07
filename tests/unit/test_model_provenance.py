from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from safetensors.torch import save_file
import torch

from agent_tool_reliability.models.provenance import (
    ModelFileSpec,
    ModelProjectPolicy,
    ModelSourceIntegrityError,
    ModelSourceSpec,
    RemoteModelMetadataError,
    build_model_manifest,
    download_verified_model,
    sha256_file,
    validate_remote_model_metadata,
    verify_local_model,
    verify_model_project_notice,
)


class _FakeApi:
    def __init__(self, info) -> None:
        self.info = info
        self.calls = []

    def model_info(self, repo_id: str, **kwargs):
        self.calls.append({"repo_id": repo_id, **kwargs})
        return self.info


class ModelProvenanceTest(unittest.TestCase):
    def make_source(self, root: Path):
        root.mkdir(parents=True, exist_ok=True)
        template = "{% if enable_thinking %}think{% else %}plain{% endif %}"
        weight_map = {
            f"model.synthetic.{index}": "model-00001-of-00002.safetensors"
            for index in range(309)
        }
        weight_map["model.embed_tokens.weight"] = "model-00001-of-00002.safetensors"
        weight_map["lm_head.weight"] = "model-00002-of-00002.safetensors"
        first_shard = root / "model-00001-of-00002.safetensors"
        second_shard = root / "model-00002-of-00002.safetensors"
        save_file(
            {
                name: torch.zeros((1,), dtype=torch.float32)
                for name, shard in weight_map.items()
                if shard == first_shard.name
            },
            first_shard,
            metadata={"format": "pt"},
        )
        save_file(
            {"lm_head.weight": torch.zeros((1,), dtype=torch.float32)},
            second_shard,
            metadata={"format": "pt"},
        )
        values = {
            ".gitattributes": b"*.safetensors filter=lfs\n",
            "LICENSE": (
                b"Apache License\nVersion 2.0, January 2004\n"
                b"Copyright 2024 Synthetic Lab\nEND OF TERMS AND CONDITIONS\n"
            ),
            "README.md": b"---\nlicense: apache-2.0\n---\n# Synthetic model\n",
            "config.json": json.dumps(
                {
                    "architectures": ["Qwen3ForCausalLM"],
                    "model_type": "qwen3",
                    "torch_dtype": "float32",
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
            ).encode(),
            "generation_config.json": json.dumps(
                {
                    "bos_token_id": 151643,
                    "do_sample": True,
                    "eos_token_id": [151645, 151643],
                    "pad_token_id": 151643,
                    "temperature": 0.6,
                    "top_k": 20,
                    "top_p": 0.95,
                }
            ).encode(),
            "merges.txt": b"#version: 0.2\na b\n",
            "model-00001-of-00002.safetensors": first_shard.read_bytes(),
            "model-00002-of-00002.safetensors": second_shard.read_bytes(),
            "model.safetensors.index.json": json.dumps(
                {"metadata": {"total_size": 1244}, "weight_map": weight_map}
            ).encode(),
            "tokenizer.json": b'{"model":{"type":"BPE"}}',
            "tokenizer_config.json": json.dumps(
                {
                    "tokenizer_class": "Qwen2Tokenizer",
                    "bos_token": None,
                    "eos_token": "<|im_end|>",
                    "pad_token": "<|endoftext|>",
                    "chat_template": template,
                }
            ).encode(),
            "vocab.json": b'{"a":0}',
        }
        kinds = {
            "merges.txt": "tokenizer",
            "tokenizer.json": "tokenizer",
            "tokenizer_config.json": "tokenizer",
            "vocab.json": "tokenizer",
            "model-00001-of-00002.safetensors": "weight",
            "model-00002-of-00002.safetensors": "weight",
        }
        lfs_paths = {
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "tokenizer.json",
        }
        file_specs = []
        paths = {}
        for index, (name, payload) in enumerate(values.items()):
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            digest = sha256(payload).hexdigest()
            lfs = digest if name in lfs_paths else None
            file_specs.append(
                ModelFileSpec(
                    path=name,
                    size_bytes=len(payload),
                    sha256=digest,
                    git_blob_sha1=f"{index + 1:040x}",
                    lfs_sha256=lfs,
                    lfs_pointer_size=100 + index if lfs else None,
                    kind=kinds.get(name, "metadata"),
                )
            )
            paths[name] = path
        source = ModelSourceSpec(
            repo_id="example/synthetic-qwen",
            repo_type="model",
            revision="c" * 40,
            files=tuple(file_specs),
            declared_license="apache-2.0",
            library_name="transformers",
            pipeline_tag="text-generation",
            tensor_payload_size_bytes=1244,
            tensor_count=311,
            checkpoint_dtype="float32",
            chat_template_sha256=sha256(template.encode()).hexdigest(),
            copyright_notice="Copyright 2024 Synthetic Lab",
            card_parameter_label="synthetic",
            card_non_embedding_parameter_label="synthetic",
        )
        return source, paths

    def make_info(self, source: ModelSourceSpec):
        siblings = []
        for file_spec in source.files:
            lfs = None
            if file_spec.lfs_sha256:
                lfs = SimpleNamespace(
                    sha256=file_spec.lfs_sha256,
                    size=file_spec.size_bytes,
                    pointer_size=file_spec.lfs_pointer_size,
                )
            siblings.append(
                SimpleNamespace(
                    rfilename=file_spec.path,
                    size=file_spec.size_bytes,
                    blob_id=file_spec.git_blob_sha1,
                    lfs=lfs,
                )
            )
        return SimpleNamespace(
            id=source.repo_id,
            sha=source.revision,
            private=False,
            gated=False,
            disabled=False,
            library_name=source.library_name,
            pipeline_tag=source.pipeline_tag,
            siblings=siblings,
            card_data=SimpleNamespace(license=source.declared_license),
        )

    def test_remote_identity_and_exact_download_arguments(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, paths = self.make_source(root)
            api = _FakeApi(self.make_info(source))
            calls = []

            def downloader(**kwargs):
                calls.append(kwargs)
                return str(paths[kwargs["filename"]])

            verified = download_verified_model(
                root / "cache",
                source=source,
                api=api,
                file_downloader=downloader,
            )

            self.assertTrue(verified.remote_metadata_verified)
            self.assertEqual(
                api.calls,
                [
                    {
                        "repo_id": source.repo_id,
                        "revision": source.revision,
                        "files_metadata": True,
                        "token": False,
                    }
                ],
            )
            self.assertEqual(len(calls), 12)
            for call in calls:
                self.assertEqual(call["repo_id"], source.repo_id)
                self.assertEqual(call["repo_type"], "model")
                self.assertEqual(call["revision"], source.revision)
                self.assertIs(call["local_files_only"], False)
                self.assertIs(call["token"], False)

            offline_calls = []

            def offline_downloader(**kwargs):
                offline_calls.append(kwargs)
                return str(paths[kwargs["filename"]])

            download_verified_model(
                root / "cache",
                source=source,
                offline=True,
                api=SimpleNamespace(
                    model_info=lambda *args, **kwargs: self.fail(
                        "offline mode must not call the remote API"
                    )
                ),
                file_downloader=offline_downloader,
            )
            self.assertTrue(
                all(call["local_files_only"] is True for call in offline_calls)
            )

    def test_remote_missing_extra_and_revision_drift_are_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            source, _ = self.make_source(Path(directory))
            info = self.make_info(source)
            info.sha = "d" * 40
            with self.assertRaises(RemoteModelMetadataError):
                validate_remote_model_metadata(info, source)

            info = self.make_info(source)
            info.siblings = info.siblings[:-1] + [
                SimpleNamespace(
                    rfilename="remote.py", size=1, blob_id="f" * 40, lfs=None
                )
            ]
            with self.assertRaises(RemoteModelMetadataError):
                validate_remote_model_metadata(info, source)

    def test_local_corruption_and_weight_index_drift_are_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            source, paths = self.make_source(Path(directory))
            verified = verify_local_model(paths, source=source)
            self.assertEqual(len(verified.file_paths), 12)

            paths["vocab.json"].write_bytes(b"changed")
            with self.assertRaises(ModelSourceIntegrityError):
                verify_local_model(paths, source=source)

        with TemporaryDirectory() as directory:
            source, paths = self.make_source(Path(directory))
            index_path = paths["model.safetensors.index.json"]
            index = json.loads(index_path.read_text())
            index["metadata"]["total_size"] = 999
            index_path.write_text(json.dumps(index))
            changed = replace(
                next(spec for spec in source.files if spec.path == index_path.name),
                size_bytes=index_path.stat().st_size,
                sha256=sha256_file(index_path),
            )
            source = replace(
                source,
                files=tuple(
                    changed if spec.path == index_path.name else spec
                    for spec in source.files
                ),
            )
            with self.assertRaises(ModelSourceIntegrityError):
                verify_local_model(paths, source=source)

    def test_notice_and_manifest_contain_tracking_boundary(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source, paths = self.make_source(root / "snapshot")
            notice = root / "NOTICE.md"
            notice.write_text("Synthetic local tracking policy.\n")
            policy = ModelProjectPolicy(
                notice_relative_path="models/notices/SYNTHETIC.md",
                notice_size_bytes=notice.stat().st_size,
                notice_sha256=sha256_file(notice),
                cached_artifact_tracking_policy="forbidden",
                persisted_upstream_text_policy="forbidden",
            )
            verify_model_project_notice(notice, policy=policy)
            verified = verify_local_model(paths, source=source)
            manifest = build_model_manifest(verified, policy=policy)

            self.assertEqual(
                manifest["security_and_tracking"]["cached_artifact_tracking_policy"],
                "forbidden",
            )
            self.assertEqual(
                manifest["license"]["project_notice"]["sha256"],
                policy.notice_sha256,
            )


if __name__ == "__main__":
    unittest.main()
