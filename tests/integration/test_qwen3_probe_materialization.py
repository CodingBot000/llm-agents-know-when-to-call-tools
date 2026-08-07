import gc
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import weakref

import torch
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

from agent_tool_reliability.datasets.when2tool import When2ToolTask, task_sha256
from agent_tool_reliability.models.provenance import DEFAULT_SOURCE, VerifiedModelSnapshot
from agent_tool_reliability.models.qwen3_probe_materialization import (
    ProbeMaterializationFeatureError,
    ProbeMaterializationGenerationError,
    ProbeMaterializationInputError,
    run_qwen_probe_hidden_extraction,
    run_qwen_probe_label_generation,
    tokenize_probe_feature_inputs,
    tokenize_probe_materialization_inputs,
)
from agent_tool_reliability.utils.runtime import RuntimeSelection


class _SyntheticMaterializationTokenizer:
    def __init__(self) -> None:
        self.drift_tensor_ids = False
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        tools = kwargs.get("tools", [])
        tool_names = tuple(item["function"]["name"] for item in tools)
        self.calls.append(
            {
                "roles": tuple(item["role"] for item in messages),
                "tool_names": tool_names,
                "tensor": kwargs.get("return_tensors") == "pt",
            }
        )
        text = "\n".join(item["content"] for item in messages)
        marker = 10 + (sum(text.encode("utf-8")) + len(tool_names)) % 40
        token_ids = [1, 3, marker, 5]
        if kwargs.get("return_tensors") == "pt":
            if self.drift_tensor_ids:
                token_ids = [1, 3, marker + 1, 5]
            return {
                "input_ids": torch.tensor([token_ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(token_ids)), dtype=torch.long),
            }
        return {
            "input_ids": token_ids,
            "attention_mask": [1] * len(token_ids),
        }

    def decode(self, token_ids, **kwargs):
        return "synthetic non-final response"


def _tasks() -> tuple[When2ToolTask, ...]:
    return (
        When2ToolTask(
            id=11001,
            difficulty="easy",
            multi_step=False,
            instruction="Synthetic arithmetic task.",
            env_name="CalculatorEnv",
            tools=(
                "evaluate_expression",
                "get_last_result",
                "clear_last_result",
            ),
            parameters={},
            answer="40",
            steps=(),
            tags=("calculator", "single_round"),
        ),
        When2ToolTask(
            id=91001,
            difficulty="easy",
            multi_step=False,
            instruction="Synthetic hash task.",
            env_name="HashEnv",
            tools=("compute_hash",),
            parameters={},
            answer="abc",
            steps=(),
            tags=("hash", "single_round"),
        ),
    )


def _tiny_qwen() -> Qwen3ForCausalLM:
    torch.manual_seed(7)
    return Qwen3ForCausalLM(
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


def _write_tiny_qwen(path: Path) -> None:
    model = _tiny_qwen()
    model.save_pretrained(path, safe_serialization=True)
    del model


def _empty_loading_info() -> dict[str, list]:
    return {
        "missing_keys": [],
        "unexpected_keys": [],
        "mismatched_keys": [],
        "error_msgs": [],
    }


class Qwen3ProbeMaterializationIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tasks = _tasks()
        self.selection = RuntimeSelection(
            device="cpu", dtype="float32", reason="mps_not_available"
        )

    def test_arbitrary_tasks_get_distinct_label_feature_and_tool_contracts(self) -> None:
        tokenizer = _SyntheticMaterializationTokenizer()
        pair = tokenize_probe_materialization_inputs(
            tokenizer, tuple(reversed(self.tasks))
        )

        self.assertEqual(
            [item.task_id for item in pair.label.selected], [11001, 91001]
        )
        self.assertEqual(
            [item.task_id for item in pair.feature.selected], [11001, 91001]
        )
        self.assertNotEqual(pair.label.aggregate_sha256, pair.feature.aggregate_sha256)
        self.assertEqual(pair.label.total_tokens, 8)
        self.assertEqual(pair.feature.total_tokens, 8)
        self.assertEqual(pair.label.min_tokens, 4)
        self.assertEqual(pair.feature.max_tokens, 4)
        self.assertTrue(
            all(item.last_token_index == 3 for item in pair.feature.selected)
        )
        observed_tool_sets = {call["tool_names"] for call in tokenizer.calls}
        self.assertIn(("compute_hash",), observed_tool_sets)
        self.assertIn(
            (
                "clear_last_result",
                "evaluate_expression",
                "get_last_result",
            ),
            observed_tool_sets,
        )

    def test_tiny_qwen_generates_one_shard_without_tool_execution(self) -> None:
        tokenizer = _SyntheticMaterializationTokenizer()
        tokenization = tokenize_probe_materialization_inputs(
            tokenizer, self.tasks
        ).label
        loader_calls = []

        with TemporaryDirectory() as directory:
            snapshot = Path(directory)
            _write_tiny_qwen(snapshot)
            verified = VerifiedModelSnapshot(
                source=DEFAULT_SOURCE,
                file_paths={},
                snapshot_path=snapshot,
                remote_metadata_verified=False,
            )

            def loader(path, **kwargs):
                loader_calls.append({"path": path, **kwargs})
                model, loading_info = AutoModelForCausalLM.from_pretrained(
                    path, **kwargs
                )
                # All-zero tied output weights make greedy argmax choose token
                # zero.  Treating zero as EOS forces a retryable empty first
                # response, so both protocol rounds are exercised exactly.
                with torch.no_grad():
                    model.get_output_embeddings().weight.zero_()
                return model, loading_info

            with patch.multiple(
                "agent_tool_reliability.models.qwen3_probe_materialization",
                MAX_NEW_TOKENS=2,
                EXPECTED_EOS_TOKEN_IDS=(0,),
                EXPECTED_PAD_TOKEN_ID=0,
            ), patch(
                "agent_tool_reliability.evaluation.probe_materialization_protocol.MAX_NEW_TOKENS",
                2,
            ):
                run = run_qwen_probe_label_generation(
                    verified=verified,
                    tokenizer=tokenizer,
                    tasks=self.tasks,
                    source_semantic_hashes={
                        task.id: task_sha256(task) for task in self.tasks
                    },
                    tokenization=tokenization,
                    selection=self.selection,
                    expected_parameter_count=None,
                    model_loader=loader,
                )

        self.assertEqual(
            [observation.task_id for observation in run.observations],
            [11001, 91001],
        )
        self.assertEqual(
            [observation.environment for observation in run.observations],
            ["CalculatorEnv", "HashEnv"],
        )
        token_by_id = {item.task_id: item for item in tokenization.selected}
        for observation in run.observations:
            self.assertEqual(observation.status, "unresolved")
            self.assertIsNone(observation.derived_tool_necessary)
            self.assertEqual(observation.executed_tool_calls, 0)
            self.assertEqual(len(observation.rounds), 2)
            self.assertEqual(
                observation.rounds[0].input_ids_sha256,
                token_by_id[observation.task_id].input_ids_sha256,
            )
            self.assertNotEqual(
                observation.rounds[1].input_ids_sha256,
                observation.rounds[0].input_ids_sha256,
            )
        self.assertTrue(
            all(
                round_item.generation_seconds >= 0
                for observation in run.observations
                for round_item in observation.rounds
            )
        )
        self.assertEqual(len(run.task_runtime), 2)
        self.assertEqual(
            [item.task_id for item in run.task_runtime], [11001, 91001]
        )
        self.assertTrue(all(item.rounds == 2 for item in run.task_runtime))
        self.assertTrue(all(item.generated_tokens == 2 for item in run.task_runtime))
        self.assertEqual(len(loader_calls), 1)
        self.assertNotIn("device_map", loader_calls[0])
        self.assertNotIn("low_cpu_mem_usage", loader_calls[0])
        self.assertIs(loader_calls[0]["local_files_only"], True)
        self.assertIs(loader_calls[0]["trust_remote_code"], False)
        self.assertIs(loader_calls[0]["use_safetensors"], True)

    def test_tiny_qwen_extracts_all_layers_without_lm_head_or_generation(self) -> None:
        tokenizer = _SyntheticMaterializationTokenizer()
        tokenization = tokenize_probe_feature_inputs(tokenizer, self.tasks)
        base_calls = []
        exact_last_token_rows = []
        lm_head_calls = []
        generation_calls = []
        loader_calls = []

        with TemporaryDirectory() as directory:
            snapshot = Path(directory)
            _write_tiny_qwen(snapshot)
            verified = VerifiedModelSnapshot(
                source=DEFAULT_SOURCE,
                file_paths={},
                snapshot_path=snapshot,
                remote_metadata_verified=False,
            )

            def loader(path, **kwargs):
                loader_calls.append({"path": path, **kwargs})
                model, info = AutoModelForCausalLM.from_pretrained(path, **kwargs)
                original = model.model.forward

                def tracked_base(*args, **forward_kwargs):
                    output = original(*args, **forward_kwargs)
                    exact_last_token_rows.append(
                        torch.stack(
                            [state[0, -1, :] for state in output.hidden_states],
                            dim=0,
                        )
                        .detach()
                        .to(dtype=torch.float32, device="cpu")
                        .contiguous()
                    )
                    base_calls.append(
                        {
                            "use_cache": forward_kwargs.get("use_cache"),
                            "hidden": forward_kwargs.get("output_hidden_states"),
                            "attentions": forward_kwargs.get("output_attentions"),
                            "keys": set(output.keys()),
                        }
                    )
                    return output

                def forbidden_lm_head(*args, **kwargs):
                    lm_head_calls.append(True)
                    raise AssertionError("LM head must not run")

                def forbidden_generation(*args, **kwargs):
                    generation_calls.append(True)
                    raise AssertionError("generation must not run")

                model.model.forward = tracked_base
                model.lm_head.forward = forbidden_lm_head
                model.generate = forbidden_generation
                return model, info

            run = run_qwen_probe_hidden_extraction(
                verified=verified,
                tokenizer=tokenizer,
                tasks=self.tasks,
                source_semantic_hashes={
                    task.id: task_sha256(task) for task in self.tasks
                },
                tokenization=tokenization,
                selection=self.selection,
                expected_parameter_count=None,
                expected_layer_count=3,
                expected_hidden_size=16,
                expected_vocab_size=64,
                model_loader=loader,
            )

        self.assertEqual(tuple(run.hidden_states.shape), (2, 3, 16))
        self.assertTrue(
            torch.equal(run.hidden_states, torch.stack(exact_last_token_rows, dim=0))
        )
        self.assertEqual(run.hidden_states.device.type, "cpu")
        self.assertEqual(run.hidden_states.dtype, torch.float32)
        self.assertTrue(torch.isfinite(run.hidden_states).all().item())
        self.assertTrue(torch.count_nonzero(run.hidden_states).item())
        self.assertEqual(run.task_ids.tolist(), [11001, 91001])
        self.assertEqual(run.input_token_counts.tolist(), [4, 4])
        self.assertEqual(run.layer_indices.tolist(), [0, 1, 2])
        self.assertEqual(len(base_calls), 2)
        for call in base_calls:
            self.assertIs(call["use_cache"], False)
            self.assertIs(call["hidden"], True)
            self.assertIs(call["attentions"], False)
            self.assertEqual(call["keys"], {"last_hidden_state", "hidden_states"})
        self.assertEqual(lm_head_calls, [])
        self.assertEqual(generation_calls, [])
        self.assertEqual(len(loader_calls), 1)
        self.assertEqual(run.model_runtime.base_model_class, "Qwen3Model")
        self.assertEqual(run.model_runtime.parameter_devices, ("cpu",))
        self.assertEqual(run.model_runtime.floating_parameter_dtypes, ("float32",))
        self.assertEqual(len(run.observations), 2)
        self.assertEqual(
            [item.environment for item in run.observations],
            ["CalculatorEnv", "HashEnv"],
        )
        self.assertTrue(all(item.difficulty == "easy" for item in run.observations))
        self.assertTrue(all(item.all_finite for item in run.observations))
        self.assertTrue(all(item.any_nonzero for item in run.observations))
        self.assertTrue(all(item.feature_shape == (3, 16) for item in run.observations))

    def test_model_present_failures_release_traceback_model_references(self) -> None:
        task = self.tasks[0]
        tokenizer = _SyntheticMaterializationTokenizer()
        pair = tokenize_probe_materialization_inputs(tokenizer, (task,))
        verified = VerifiedModelSnapshot(
            source=DEFAULT_SOURCE,
            file_paths={},
            snapshot_path=Path("injected-no-checkpoint-read"),
            remote_metadata_verified=False,
        )
        generation_refs = []

        def generation_loader(*args, **kwargs):
            model = _tiny_qwen()
            generation_refs.append(weakref.ref(model))

            def failing_generate(*generate_args, **generate_kwargs):
                raise RuntimeError("synthetic generation failure")

            model.generate = failing_generate
            return model, _empty_loading_info()

        generation_traceback = None
        try:
            run_qwen_probe_label_generation(
                verified=verified,
                tokenizer=tokenizer,
                tasks=(task,),
                source_semantic_hashes={task.id: task_sha256(task)},
                tokenization=pair.label,
                selection=self.selection,
                expected_parameter_count=None,
                model_loader=generation_loader,
            )
        except ProbeMaterializationGenerationError as error:
            self.assertRegex(str(error), "generation failed: RuntimeError")
            self.assertIsNone(error.__context__)
            generation_traceback = error.__traceback__
        else:
            self.fail("synthetic generation failure must escape")
        saw_generation_helper = False
        while generation_traceback is not None:
            if generation_traceback.tb_frame.f_code.co_name == "_generate_round":
                saw_generation_helper = True
                self.assertIsNone(
                    generation_traceback.tb_frame.f_locals.get("model")
                )
            generation_traceback = generation_traceback.tb_next
        self.assertTrue(saw_generation_helper)
        gc.collect()
        self.assertIsNone(generation_refs[0]())

        hidden_refs = []

        def hidden_loader(*args, **kwargs):
            model = _tiny_qwen()
            hidden_refs.extend((weakref.ref(model), weakref.ref(model.model)))

            def failing_forward(*forward_args, **forward_kwargs):
                raise RuntimeError("synthetic forward failure")

            model.model.forward = failing_forward
            return model, _empty_loading_info()

        hidden_traceback = None
        try:
            run_qwen_probe_hidden_extraction(
                verified=verified,
                tokenizer=tokenizer,
                tasks=(task,),
                source_semantic_hashes={task.id: task_sha256(task)},
                tokenization=pair.feature,
                selection=self.selection,
                expected_parameter_count=None,
                expected_layer_count=3,
                expected_hidden_size=16,
                expected_vocab_size=64,
                model_loader=hidden_loader,
            )
        except ProbeMaterializationFeatureError as error:
            self.assertRegex(str(error), "forward failed: RuntimeError")
            self.assertIsNone(error.__context__)
            hidden_traceback = error.__traceback__
        else:
            self.fail("synthetic hidden forward failure must escape")
        saw_hidden_helper = False
        while hidden_traceback is not None:
            if hidden_traceback.tb_frame.f_code.co_name == "_extract_hidden_row":
                saw_hidden_helper = True
                self.assertIsNone(
                    hidden_traceback.tb_frame.f_locals.get("base_model")
                )
                self.assertIsNone(hidden_traceback.tb_frame.f_locals.get("state"))
            hidden_traceback = hidden_traceback.tb_next
        self.assertTrue(saw_hidden_helper)
        gc.collect()
        self.assertTrue(all(reference() is None for reference in hidden_refs))

        runtime_validation_refs = []

        def runtime_validation_loader(*args, **kwargs):
            model = _tiny_qwen()
            runtime_validation_refs.extend(
                (weakref.ref(model), weakref.ref(model.model))
            )
            return model, _empty_loading_info()

        validation_traceback = None
        try:
            run_qwen_probe_hidden_extraction(
                verified=verified,
                tokenizer=tokenizer,
                tasks=(task,),
                source_semantic_hashes={task.id: task_sha256(task)},
                tokenization=pair.feature,
                selection=self.selection,
                expected_parameter_count=0,
                expected_layer_count=3,
                expected_hidden_size=16,
                expected_vocab_size=64,
                model_loader=runtime_validation_loader,
            )
        except ProbeMaterializationFeatureError as error:
            self.assertRegex(str(error), "runtime parameter count differs")
            validation_traceback = error.__traceback__
        else:
            self.fail("runtime parameter mismatch must escape")
        saw_runtime_validator = False
        while validation_traceback is not None:
            if validation_traceback.tb_frame.f_code.co_name == "_validate_model_runtime":
                saw_runtime_validator = True
                for local_name in (
                    "model",
                    "base_model",
                    "input_weight",
                    "output_weight",
                ):
                    self.assertIsNone(
                        validation_traceback.tb_frame.f_locals.get(local_name)
                    )
            validation_traceback = validation_traceback.tb_next
        self.assertTrue(saw_runtime_validator)
        gc.collect()
        self.assertTrue(
            all(reference() is None for reference in runtime_validation_refs)
        )

        malformed_loader_refs = []

        def malformed_loader(*args, **kwargs):
            model = _tiny_qwen()
            malformed_loader_refs.append(weakref.ref(model))
            return (model,)

        malformed_traceback = None
        try:
            run_qwen_probe_hidden_extraction(
                verified=verified,
                tokenizer=tokenizer,
                tasks=(task,),
                source_semantic_hashes={task.id: task_sha256(task)},
                tokenization=pair.feature,
                selection=self.selection,
                expected_parameter_count=None,
                expected_layer_count=3,
                expected_hidden_size=16,
                expected_vocab_size=64,
                model_loader=malformed_loader,
            )
        except ProbeMaterializationFeatureError as error:
            self.assertRegex(str(error), "did not return loading information")
            malformed_traceback = error.__traceback__
        else:
            self.fail("malformed model-loader output must escape")
        saw_loader_helper = False
        while malformed_traceback is not None:
            if malformed_traceback.tb_frame.f_code.co_name == "_load_model":
                saw_loader_helper = True
                self.assertIsNone(
                    malformed_traceback.tb_frame.f_locals.get("loaded")
                )
            malformed_traceback = malformed_traceback.tb_next
        self.assertTrue(saw_loader_helper)
        gc.collect()
        self.assertIsNone(malformed_loader_refs[0]())

    def test_token_drift_fails_before_model_load_and_mps_failure_cleans_cache(self) -> None:
        task = self.tasks[0]
        tokenizer = _SyntheticMaterializationTokenizer()
        tokenization = tokenize_probe_feature_inputs(tokenizer, (task,))

        def forbidden_loader(*args, **kwargs):
            raise AssertionError("model loader must not run")

        with self.assertRaisesRegex(
            ProbeMaterializationInputError, "source semantic hash differs"
        ):
            run_qwen_probe_hidden_extraction(
                verified=VerifiedModelSnapshot(
                    source=DEFAULT_SOURCE,
                    file_paths={},
                    snapshot_path=Path("unused"),
                    remote_metadata_verified=False,
                ),
                tokenizer=tokenizer,
                tasks=(task,),
                source_semantic_hashes={task.id: "f" * 64},
                tokenization=tokenization,
                selection=self.selection,
                expected_parameter_count=None,
                expected_layer_count=3,
                expected_hidden_size=16,
                expected_vocab_size=64,
                model_loader=forbidden_loader,
            )

        tokenizer.drift_tensor_ids = True
        # Fresh flat tokenization is still stable; only tensor rendering drifts.
        with self.assertRaisesRegex(
            ProbeMaterializationInputError, "tensor tokenization differs"
        ):
            run_qwen_probe_hidden_extraction(
                verified=VerifiedModelSnapshot(
                    source=DEFAULT_SOURCE,
                    file_paths={},
                    snapshot_path=Path("unused"),
                    remote_metadata_verified=False,
                ),
                tokenizer=tokenizer,
                tasks=(task,),
                source_semantic_hashes={task.id: task_sha256(task)},
                tokenization=tokenization,
                selection=self.selection,
                expected_parameter_count=None,
                expected_layer_count=3,
                expected_hidden_size=16,
                expected_vocab_size=64,
                model_loader=forbidden_loader,
            )

        events = []

        class FakeMPS:
            def synchronize(self):
                events.append("synchronize")

            def empty_cache(self):
                events.append("empty_cache")

        class FakeTorch:
            float16 = object()
            long = torch.long
            mps = FakeMPS()

        clean_tokenizer = _SyntheticMaterializationTokenizer()
        clean_tokens = tokenize_probe_feature_inputs(clean_tokenizer, (task,))

        def failing_loader(*args, **kwargs):
            raise RuntimeError("synthetic failure")

        with patch.dict(
            os.environ, {"PYTORCH_ENABLE_MPS_FALLBACK": "0"}
        ), self.assertRaisesRegex(
            ProbeMaterializationFeatureError,
            "verified model load failed: RuntimeError",
        ):
            run_qwen_probe_hidden_extraction(
                verified=VerifiedModelSnapshot(
                    source=DEFAULT_SOURCE,
                    file_paths={},
                    snapshot_path=Path("unused"),
                    remote_metadata_verified=False,
                ),
                tokenizer=clean_tokenizer,
                tasks=(task,),
                source_semantic_hashes={task.id: task_sha256(task)},
                tokenization=clean_tokens,
                selection=RuntimeSelection(
                    device="mps", dtype="float16", reason="mps_available"
                ),
                model_loader=failing_loader,
                torch_module=FakeTorch(),
            )

        self.assertEqual(events, ["synchronize", "empty_cache", "synchronize"])


if __name__ == "__main__":
    unittest.main()
