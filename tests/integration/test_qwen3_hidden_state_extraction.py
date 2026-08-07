from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

from agent_tool_reliability.datasets.when2tool import When2ToolTask, task_sha256
from agent_tool_reliability.models.provenance import DEFAULT_SOURCE, VerifiedModelSnapshot
from agent_tool_reliability.models.qwen3_generation import EXPECTED_SELECTED_IDS
from agent_tool_reliability.models.qwen3_hidden_states import (
    HiddenStateExtractionError,
    LabelJoinItem,
    LabelJoinSummary,
    run_qwen_hidden_state_extraction,
    tokenize_feature_inputs,
)
from agent_tool_reliability.utils.runtime import RuntimeSelection


class _SyntheticFeatureTokenizer:
    def __init__(self) -> None:
        self.wrong_tensor_mask = False
        self.drift_tensor_ids = False

    def apply_chat_template(self, messages, **kwargs):
        user_content = messages[-1]["content"]
        marker = 10 + sum(user_content.encode("utf-8")) % 40
        token_ids = [1, 3, marker, 2]
        if kwargs.get("return_tensors") == "pt":
            if self.drift_tensor_ids:
                token_ids = [1, 3, marker + 1, 2]
            attention_mask = [1, 1, 1, 1]
            if self.wrong_tensor_mask:
                attention_mask[-1] = 0
            return {
                "input_ids": torch.tensor([token_ids], dtype=torch.long),
                "attention_mask": torch.tensor(
                    [attention_mask], dtype=torch.long
                ),
            }
        return {
            "input_ids": token_ids,
            "attention_mask": [1, 1, 1, 1],
        }


def _synthetic_tasks() -> tuple[When2ToolTask, ...]:
    tasks = []
    for index, task_id in enumerate(EXPECTED_SELECTED_IDS):
        difficulty = "easy" if index < 4 else "medium" if index < 8 else "hard"
        tasks.append(
            When2ToolTask(
                id=task_id,
                difficulty=difficulty,
                multi_step=False,
                instruction=f"Synthetic arithmetic task {index}.",
                env_name="CalculatorEnv",
                tools=(
                    "evaluate_expression",
                    "get_last_result",
                    "clear_last_result",
                ),
                parameters={},
                answer=str(index),
                steps=(),
                tags=("calculator", "synthetic"),
            )
        )
    return tuple(tasks)


def _synthetic_labels(
    tasks: tuple[When2ToolTask, ...],
) -> LabelJoinSummary:
    items = []
    for index, task in enumerate(tasks):
        if index < 6:
            label = 0
            status = "correct"
            terminal_reason = "exact_match"
        elif index < 11:
            label = 1
            status = "wrong_value"
            terminal_reason = "numeric_mismatch"
        else:
            label = None
            status = "unresolved"
            terminal_reason = "length_limit"
        items.append(
            LabelJoinItem(
                task_id=task.id,
                difficulty=task.difficulty,
                source_semantic_sha256=task_sha256(task),
                derived_tool_necessary=label,
                status=status,
                terminal_reason=terminal_reason,
            )
        )
    return LabelJoinSummary(
        selected=tuple(items),
        binary_valid_count=11,
        unresolved_count=1,
        label_zero_count=6,
        label_one_count=5,
        probe_training_allowed=False,
    )


def _write_tiny_qwen_snapshot(path: Path) -> None:
    torch.manual_seed(7)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            max_position_embeddings=64,
            tie_word_embeddings=True,
            attention_dropout=0.0,
            eos_token_id=2,
            pad_token_id=0,
        )
    )
    model.save_pretrained(path, safe_serialization=True)
    del model


class Qwen3HiddenStateExtractionIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = _synthetic_tasks()
        self.labels = _synthetic_labels(self.tasks)
        self.selection = RuntimeSelection(
            device="cpu", dtype="float32", reason="mps_not_available"
        )

    def _run_with_tiny_model(
        self,
        *,
        tokenizer: _SyntheticFeatureTokenizer,
        run_tasks: tuple[When2ToolTask, ...],
    ):
        tokenization = tokenize_feature_inputs(tokenizer, self.tasks)
        source_hashes = {task.id: task_sha256(task) for task in run_tasks}
        base_calls = []
        lm_head_calls = []
        generation_calls = []
        loader_calls = []

        with TemporaryDirectory() as directory:
            snapshot = Path(directory)
            _write_tiny_qwen_snapshot(snapshot)
            verified = VerifiedModelSnapshot(
                source=DEFAULT_SOURCE,
                file_paths={},
                snapshot_path=snapshot,
                remote_metadata_verified=False,
            )

            def model_loader(path, **kwargs):
                loader_calls.append({"path": path, **kwargs})
                model, loading_info = AutoModelForCausalLM.from_pretrained(
                    path, **kwargs
                )
                original_base_forward = model.model.forward

                def tracked_base_forward(*args, **forward_kwargs):
                    output = original_base_forward(*args, **forward_kwargs)
                    base_calls.append(
                        {
                            "use_cache": forward_kwargs.get("use_cache"),
                            "output_hidden_states": forward_kwargs.get(
                                "output_hidden_states"
                            ),
                            "output_attentions": forward_kwargs.get(
                                "output_attentions"
                            ),
                            "return_dict": forward_kwargs.get("return_dict"),
                            "keys": set(output.keys()),
                            "cache": getattr(output, "past_key_values", None),
                            "attentions": getattr(output, "attentions", None),
                            "has_logits": hasattr(output, "logits"),
                        }
                    )
                    return output

                def forbidden_lm_head(*args, **kwargs):
                    lm_head_calls.append(True)
                    raise AssertionError("LM head must not run")

                def forbidden_generation(*args, **kwargs):
                    generation_calls.append(True)
                    raise AssertionError("generation must not run")

                model.model.forward = tracked_base_forward
                model.lm_head.forward = forbidden_lm_head
                model.generate = forbidden_generation
                return model, loading_info

            run = run_qwen_hidden_state_extraction(
                verified=verified,
                tokenizer=tokenizer,
                tasks=run_tasks,
                source_semantic_hashes=source_hashes,
                tokenization=tokenization,
                labels=self.labels,
                selection=self.selection,
                expected_parameter_count=None,
                expected_layer_count=3,
                expected_hidden_size=16,
                expected_vocab_size=64,
                model_loader=model_loader,
            )

        return {
            "run": run,
            "tokenization": tokenization,
            "base_calls": base_calls,
            "lm_head_calls": lm_head_calls,
            "generation_calls": generation_calls,
            "loader_calls": loader_calls,
        }

    def test_tiny_qwen_returns_cpu_float32_last_input_states_without_lm_outputs(
        self,
    ) -> None:
        run_tasks = self.tasks[:2]
        result = self._run_with_tiny_model(
            tokenizer=_SyntheticFeatureTokenizer(),
            run_tasks=run_tasks,
        )
        run = result["run"]

        self.assertEqual(tuple(run.hidden_states.shape), (2, 3, 16))
        self.assertEqual(run.hidden_states.device.type, "cpu")
        self.assertEqual(run.hidden_states.dtype, torch.float32)
        self.assertTrue(torch.isfinite(run.hidden_states).all().item())
        self.assertTrue(torch.count_nonzero(run.hidden_states).item())
        self.assertEqual(run.task_ids.tolist(), [task.id for task in run_tasks])
        self.assertEqual(run.task_ids.dtype, torch.int64)
        self.assertEqual(run.input_token_counts.tolist(), [4, 4])
        self.assertEqual(run.layer_indices.tolist(), [0, 1, 2])

        self.assertEqual(len(result["base_calls"]), len(run_tasks))
        for call in result["base_calls"]:
            self.assertIs(call["use_cache"], False)
            self.assertIs(call["output_hidden_states"], True)
            self.assertIs(call["output_attentions"], False)
            self.assertIs(call["return_dict"], True)
            self.assertEqual(
                call["keys"], {"last_hidden_state", "hidden_states"}
            )
            self.assertIsNone(call["cache"])
            self.assertIsNone(call["attentions"])
            self.assertFalse(call["has_logits"])
        self.assertEqual(result["lm_head_calls"], [])
        self.assertEqual(result["generation_calls"], [])

        self.assertEqual(len(run.observations), len(run_tasks))
        token_by_id = {
            item.task_id: item for item in result["tokenization"].selected
        }
        label_by_id = {item.task_id: item for item in self.labels.selected}
        for observation, task in zip(run.observations, run_tasks, strict=True):
            expected_input = token_by_id[task.id]
            expected_label = label_by_id[task.id]
            self.assertEqual(observation.task_id, task.id)
            self.assertEqual(
                observation.source_semantic_sha256, task_sha256(task)
            )
            self.assertEqual(
                observation.input_ids_sha256, expected_input.input_ids_sha256
            )
            self.assertEqual(
                observation.input_token_count, expected_input.token_count
            )
            self.assertEqual(
                observation.derived_tool_necessary,
                expected_label.derived_tool_necessary,
            )
            self.assertEqual(observation.feature_shape, (3, 16))
            self.assertTrue(observation.all_finite)
            self.assertTrue(observation.any_nonzero)

        runtime = run.model_runtime
        self.assertEqual(runtime.model_class, "Qwen3ForCausalLM")
        self.assertEqual(runtime.base_model_class, "Qwen3Model")
        self.assertEqual(runtime.parameter_devices, ("cpu",))
        self.assertEqual(runtime.floating_parameter_dtypes, ("float32",))
        self.assertTrue(runtime.base_transformer_forward)
        self.assertTrue(runtime.output_hidden_states_requested)
        self.assertFalse(runtime.output_attentions_requested)
        self.assertFalse(runtime.cache_requested)
        self.assertFalse(runtime.logits_computed)
        self.assertFalse(runtime.generation_performed)
        self.assertTrue(runtime.input_output_embeddings_tied)
        self.assertTrue(
            all(value == 0 for value in runtime.loading_info_counts.values())
        )
        self.assertEqual(len(result["loader_calls"]), 1)
        loader_call = result["loader_calls"][0]
        self.assertIs(loader_call["local_files_only"], True)
        self.assertIs(loader_call["trust_remote_code"], False)
        self.assertIs(loader_call["use_safetensors"], True)
        self.assertEqual(loader_call["torch_dtype"], torch.float32)
        self.assertNotIn("device_map", loader_call)
        self.assertNotIn("low_cpu_mem_usage", loader_call)

    def test_source_token_and_label_joins_fail_before_model_load(self) -> None:
        tokenizer = _SyntheticFeatureTokenizer()
        tokenization = tokenize_feature_inputs(tokenizer, self.tasks)
        task = self.tasks[0]
        source_hashes = {task.id: task_sha256(task)}

        def forbidden_loader(*args, **kwargs):
            raise AssertionError("model loader must not run")

        bad_input = replace(
            tokenization.selected[0], source_semantic_sha256="f" * 64
        )
        bad_tokenization = replace(
            tokenization,
            selected=(bad_input, *tokenization.selected[1:]),
        )
        with self.assertRaisesRegex(
            HiddenStateExtractionError, "semantic hash differs"
        ):
            run_qwen_hidden_state_extraction(
                verified=VerifiedModelSnapshot(
                    source=DEFAULT_SOURCE,
                    file_paths={},
                    snapshot_path=Path("unused-synthetic-snapshot"),
                    remote_metadata_verified=False,
                ),
                tokenizer=tokenizer,
                tasks=(task,),
                source_semantic_hashes=source_hashes,
                tokenization=bad_tokenization,
                labels=self.labels,
                selection=self.selection,
                model_loader=forbidden_loader,
            )

        bad_label = replace(
            self.labels.selected[0], source_semantic_sha256="e" * 64
        )
        bad_labels = replace(
            self.labels,
            selected=(bad_label, *self.labels.selected[1:]),
        )
        with self.assertRaisesRegex(
            HiddenStateExtractionError, "semantic hash differs"
        ):
            run_qwen_hidden_state_extraction(
                verified=VerifiedModelSnapshot(
                    source=DEFAULT_SOURCE,
                    file_paths={},
                    snapshot_path=Path("unused-synthetic-snapshot"),
                    remote_metadata_verified=False,
                ),
                tokenizer=tokenizer,
                tasks=(task,),
                source_semantic_hashes=source_hashes,
                tokenization=tokenization,
                labels=bad_labels,
                selection=self.selection,
                model_loader=forbidden_loader,
            )

    def test_tensor_token_drift_is_rejected_before_base_forward(self) -> None:
        tokenizer = _SyntheticFeatureTokenizer()
        tokenize_feature_inputs(tokenizer, self.tasks)
        tokenizer.drift_tensor_ids = True
        with self.assertRaisesRegex(
            HiddenStateExtractionError, "tensor tokenization differs"
        ):
            self._run_with_tiny_model(
                tokenizer=tokenizer,
                run_tasks=self.tasks[:1],
            )

    def test_wrong_attention_mask_is_rejected_before_base_forward(self) -> None:
        tokenizer = _SyntheticFeatureTokenizer()
        tokenize_feature_inputs(tokenizer, self.tasks)
        tokenizer.wrong_tensor_mask = True
        with self.assertRaisesRegex(
            HiddenStateExtractionError, "all-one mask"
        ):
            self._run_with_tiny_model(
                tokenizer=tokenizer,
                run_tasks=self.tasks[:1],
            )

    def test_mps_model_loader_failure_runs_ordered_cache_cleanup(self) -> None:
        tokenizer = _SyntheticFeatureTokenizer()
        tokenization = tokenize_feature_inputs(tokenizer, self.tasks)
        task = self.tasks[0]
        events = []

        class FakeMPS:
            def synchronize(self):
                events.append("synchronize")

            def empty_cache(self):
                events.append("empty_cache")

        class FakeTorch:
            float16 = object()
            mps = FakeMPS()

        def failing_loader(*args, **kwargs):
            raise RuntimeError("synthetic loader failure")

        with patch.dict(
            os.environ, {"PYTORCH_ENABLE_MPS_FALLBACK": "0"}
        ), self.assertRaisesRegex(
            HiddenStateExtractionError,
            "verified model load failed: RuntimeError",
        ):
            run_qwen_hidden_state_extraction(
                verified=VerifiedModelSnapshot(
                    source=DEFAULT_SOURCE,
                    file_paths={},
                    snapshot_path=Path("unused-synthetic-snapshot"),
                    remote_metadata_verified=False,
                ),
                tokenizer=tokenizer,
                tasks=(task,),
                source_semantic_hashes={task.id: task_sha256(task)},
                tokenization=tokenization,
                labels=self.labels,
                selection=RuntimeSelection(
                    device="mps", dtype="float16", reason="mps_available"
                ),
                model_loader=failing_loader,
                torch_module=FakeTorch(),
            )

        self.assertEqual(
            events, ["synchronize", "empty_cache", "synchronize"]
        )

    def test_base_forward_failure_collects_and_propagates_extraction_error(
        self,
    ) -> None:
        tokenizer = _SyntheticFeatureTokenizer()
        tokenization = tokenize_feature_inputs(tokenizer, self.tasks)
        task = self.tasks[0]
        base_forward_calls = []

        with TemporaryDirectory() as directory:
            snapshot = Path(directory)
            _write_tiny_qwen_snapshot(snapshot)
            verified = VerifiedModelSnapshot(
                source=DEFAULT_SOURCE,
                file_paths={},
                snapshot_path=snapshot,
                remote_metadata_verified=False,
            )

            def model_loader(path, **kwargs):
                model, loading_info = AutoModelForCausalLM.from_pretrained(
                    path, **kwargs
                )

                def failing_base_forward(*args, **forward_kwargs):
                    base_forward_calls.append(forward_kwargs)
                    raise RuntimeError("synthetic base forward failure")

                model.model.forward = failing_base_forward
                return model, loading_info

            with patch(
                "agent_tool_reliability.models.qwen3_hidden_states.gc.collect",
                return_value=0,
            ) as collect, self.assertRaises(
                HiddenStateExtractionError
            ) as caught:
                run_qwen_hidden_state_extraction(
                    verified=verified,
                    tokenizer=tokenizer,
                    tasks=(task,),
                    source_semantic_hashes={task.id: task_sha256(task)},
                    tokenization=tokenization,
                    labels=self.labels,
                    selection=self.selection,
                    expected_parameter_count=None,
                    expected_layer_count=3,
                    expected_hidden_size=16,
                    expected_vocab_size=64,
                    model_loader=model_loader,
                )

        self.assertEqual(len(base_forward_calls), 1)
        self.assertGreaterEqual(collect.call_count, 1)
        message = str(caught.exception)
        self.assertEqual(
            message,
            f"task {task.id} base-transformer forward failed: RuntimeError",
        )
        self.assertNotIn(task.instruction, message)
        self.assertNotIn("derived_tool_necessary", message)


if __name__ == "__main__":
    unittest.main()
