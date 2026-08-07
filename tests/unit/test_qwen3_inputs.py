from dataclasses import replace
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_tool_reliability.datasets.when2tool import When2ToolTask
from agent_tool_reliability.models.provenance import (
    DEFAULT_SOURCE,
    VerifiedModelSnapshot,
    sha256_file,
    write_json_atomic,
)
from agent_tool_reliability.models.qwen3 import (
    DEFAULT_INPUT_PROTOCOL,
    EXCLUDED_SCOPES,
    PERSISTENCE_FLAGS,
    ForwardSmokeError,
    ModelSmokeError,
    TokenizerSmokeError,
    load_verified_tokenizer,
    run_forward_smoke,
    tokenize_selected_tasks,
    validate_report_safety,
    verify_forward_report,
)
from agent_tool_reliability.utils.runtime import RuntimeSelection


def synthetic_tasks():
    tasks = []
    for index in range(12):
        tasks.append(
            When2ToolTask(
                id=11001 + index,
                difficulty="easy" if index < 4 else "medium" if index < 8 else "hard",
                multi_step=False,
                instruction=f"Synthetic instruction {index}",
                env_name="CalculatorEnv",
                tools=("evaluate_expression", "get_last_result", "clear_last_result"),
                parameters={},
                answer=str(index),
                steps=(),
                tags=("calculator", "single_round"),
            )
        )
    return tasks


class _FakeTokenizer:
    is_fast = True
    vocab_size = 151643
    chat_template = "synthetic-template"

    def __init__(self, token_count: int = 4) -> None:
        self.token_count = token_count
        self.calls = []

    def __len__(self):
        return 151669

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        count = self.token_count + len(messages[0]["content"]) % 3
        return {"input_ids": list(range(count)), "attention_mask": [1] * count}


class Qwen3InputTest(unittest.TestCase):
    def test_verified_tokenizer_loader_is_local_and_disables_remote_code(self) -> None:
        template = "synthetic-template"
        calls = []

        class LoaderResult(_FakeTokenizer):
            bos_token_id = None
            eos_token_id = 151645
            pad_token_id = 151643
            chat_template = template

        def loader(path, **kwargs):
            calls.append({"path": path, **kwargs})
            return LoaderResult()

        with TemporaryDirectory() as directory, patch(
            "agent_tool_reliability.models.qwen3.CHAT_TEMPLATE_SHA256",
            sha256(template.encode()).hexdigest(),
        ):
            verified = VerifiedModelSnapshot(
                source=DEFAULT_SOURCE,
                file_paths={},
                snapshot_path=Path(directory),
                remote_metadata_verified=False,
            )
            tokenizer = load_verified_tokenizer(
                verified,
                tokenizer_loader=loader,
            )

        self.assertIsInstance(tokenizer, LoaderResult)
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0]["local_files_only"], True)
        self.assertIs(calls[0]["token"], False)
        self.assertIs(calls[0]["trust_remote_code"], False)
        self.assertIs(calls[0]["use_fast"], True)

    def test_shuffle_does_not_change_hash_and_protocol_has_no_tools(self) -> None:
        tasks = synthetic_tasks()
        tokenizer = _FakeTokenizer()
        first = tokenize_selected_tasks(tokenizer, tasks)
        random.Random(17).shuffle(tasks)
        second = tokenize_selected_tasks(_FakeTokenizer(), tasks)

        self.assertEqual(first.aggregate_sha256, second.aggregate_sha256)
        self.assertEqual([item.task_id for item in first.selected], sorted(task.id for task in tasks))
        for messages, kwargs in tokenizer.calls:
            self.assertEqual([message["role"] for message in messages], ["user"])
            self.assertNotIn("tools", kwargs)
            self.assertIs(kwargs["enable_thinking"], False)
            self.assertIs(kwargs["add_generation_prompt"], True)
            self.assertIs(kwargs["return_dict"], True)

    def test_non_truncating_token_cap_is_fail_closed(self) -> None:
        protocol = replace(DEFAULT_INPUT_PROTOCOL, max_input_tokens=128)
        with self.assertRaises(TokenizerSmokeError):
            tokenize_selected_tasks(_FakeTokenizer(token_count=129), synthetic_tasks(), protocol=protocol)

    def test_report_rejects_persisted_sensitive_values(self) -> None:
        safe = {
            "status": "success",
            "persistence": dict(PERSISTENCE_FLAGS),
        }
        validate_report_safety(safe)
        with self.assertRaises(ModelSmokeError):
            validate_report_safety(
                {
                    "status": "success",
                    "prompt": "must not persist",
                    "persistence": dict(PERSISTENCE_FLAGS),
                }
            )
        with self.assertRaises(ModelSmokeError):
            validate_report_safety(
                {
                    "status": "success",
                    "persistence": {
                        **PERSISTENCE_FLAGS,
                        "prompt_text_persisted": True,
                    },
                }
            )
        with self.assertRaises(ModelSmokeError):
            validate_report_safety(
                {"status": "success", "persistence": {}}
            )
        with self.assertRaises(ModelSmokeError):
            validate_report_safety(
                {
                    "status": "success",
                    "prompt_text": "must not persist",
                    "persistence": dict(PERSISTENCE_FLAGS),
                }
            )

    def test_mps_forward_rejects_enabled_pytorch_fallback(self) -> None:
        with TemporaryDirectory() as directory:
            verified = VerifiedModelSnapshot(
                source=DEFAULT_SOURCE,
                file_paths={},
                snapshot_path=Path(directory),
                remote_metadata_verified=False,
            )
            loader_called = False

            def loader(*args, **kwargs):
                nonlocal loader_called
                loader_called = True
                raise AssertionError("loader must not run")

            with patch.dict(
                "os.environ", {"PYTORCH_ENABLE_MPS_FALLBACK": "1"}
            ), self.assertRaises(ForwardSmokeError):
                run_forward_smoke(
                    verified=verified,
                    tokenizer=_FakeTokenizer(),
                    task=synthetic_tasks()[0],
                    selection=RuntimeSelection(
                        device="mps", dtype="float16", reason="mps_available"
                    ),
                    model_loader=loader,
                    torch_module=object(),
                )
            self.assertFalse(loader_called)

    def test_forward_report_verifier_rejects_schema_and_cache_drift(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            model_manifest = root / "model.json"
            dataset_manifest = root / "dataset.json"
            protocol_config = root / "protocol.json"
            report_path = root / "report.json"
            write_json_atomic(model_manifest, {"synthetic": "model"})
            write_json_atomic(dataset_manifest, {"synthetic": "dataset"})
            protocol = {
                "model_contract": {
                    "repo_id": "Qwen/Qwen3-1.7B",
                    "revision": DEFAULT_SOURCE.revision,
                },
                "dataset_contract": {"selected_ids": [11001]},
                "tokenization": {
                    "aggregate_sha256": "a" * 64,
                    "selected": [{"task_id": 11001, "token_count": 4}],
                    "total_tokens": 4,
                    "min_tokens": 4,
                    "max_tokens": 4,
                },
                "forward": {
                    "task_id": 11001,
                    "expected_logits_shape": [1, 1, 151936],
                    "attention_implementation": "eager",
                    "logits_to_keep": 1,
                },
            }
            write_json_atomic(protocol_config, protocol)
            empty_memory = {
                "current_allocated_bytes": None,
                "driver_allocated_bytes": None,
                "recommended_max_bytes": None,
            }
            report = {
                "report_version": 1,
                "status": "success",
                "scope": "phase1c-full-model-single-forward",
                "model": {
                    "repo_id": "Qwen/Qwen3-1.7B",
                    "revision": DEFAULT_SOURCE.revision,
                    "manifest_sha256": sha256_file(model_manifest),
                },
                "dataset": {
                    "manifest_sha256": sha256_file(dataset_manifest),
                    "selected_ids": [11001],
                },
                "protocol": {
                    "config_sha256": sha256_file(protocol_config),
                    "tokenization_aggregate_sha256": "a" * 64,
                    "input_count": 1,
                    "total_tokens": 4,
                    "min_tokens": 4,
                    "max_tokens": 4,
                },
                "runtime": {
                    "device": "cpu",
                    "dtype": "float32",
                    "reason": "mps_not_available",
                },
                "forward": {
                    "task_id": 11001,
                    "input_shape": [1, 4],
                    "logits_shape": [1, 1, 151936],
                    "logits_device": "cpu",
                    "logits_dtype": "float32",
                    "last_token_logits_finite": True,
                    "hidden_states_requested": False,
                    "hidden_states_returned": False,
                    "cache_requested": False,
                    "cache_returned": False,
                    "generation_performed": False,
                    "attention_implementation": "eager",
                    "logits_to_keep": 1,
                    "model_class": "Qwen3ForCausalLM",
                    "runtime_parameter_count": 1_720_574_976,
                    "input_output_embeddings_tied": True,
                    "model_memory_footprint_bytes": 6_882_300_160,
                    "parameter_devices": ["cpu"],
                    "floating_parameter_dtypes": ["float32"],
                    "checkpoint_load_seconds": 0.0,
                    "device_transfer_seconds": 0.0,
                    "forward_seconds": 0.0,
                    "mps_memory_before_load": dict(empty_memory),
                    "mps_memory_after_device_transfer": dict(empty_memory),
                    "mps_memory_after_forward": dict(empty_memory),
                    "loading_info_counts": {
                        "error_msgs": 0,
                        "mismatched_keys": 0,
                        "missing_keys": 0,
                        "unexpected_keys": 0,
                    },
                },
                "persistence": dict(PERSISTENCE_FLAGS),
                "excluded_scopes": list(EXCLUDED_SCOPES),
            }
            write_json_atomic(report_path, report)
            verify_forward_report(
                report_path,
                model_manifest_path=model_manifest,
                dataset_manifest_path=dataset_manifest,
                protocol_config_path=protocol_config,
            )

            cache_drift = deepcopy(report)
            cache_drift["forward"]["cache_returned"] = True
            write_json_atomic(report_path, cache_drift)
            with self.assertRaises(ModelSmokeError):
                verify_forward_report(
                    report_path,
                    model_manifest_path=model_manifest,
                    dataset_manifest_path=dataset_manifest,
                    protocol_config_path=protocol_config,
                )

            schema_drift = deepcopy(report)
            del schema_drift["forward"]["logits_shape"]
            write_json_atomic(report_path, schema_drift)
            with self.assertRaises(ModelSmokeError):
                verify_forward_report(
                    report_path,
                    model_manifest_path=model_manifest,
                    dataset_manifest_path=dataset_manifest,
                    protocol_config_path=protocol_config,
                )


if __name__ == "__main__":
    unittest.main()
