from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

from agent_tool_reliability.datasets.when2tool import When2ToolTask, task_sha256
from agent_tool_reliability.models.provenance import DEFAULT_SOURCE, VerifiedModelSnapshot
from agent_tool_reliability.models.qwen3_generation import run_qwen_label_generation
from agent_tool_reliability.utils.runtime import RuntimeSelection


class _SyntheticGenerationTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        if kwargs.get("return_tensors") != "pt":
            raise AssertionError("integration adapter expects tensor rendering")
        return {
            "input_ids": torch.tensor([[1, 3, 4, 5]], dtype=torch.long),
            "attention_mask": torch.ones((1, 4), dtype=torch.long),
        }

    def decode(self, token_ids, **kwargs):
        return "synthetic non-final response"


class Qwen3LabelGenerationIntegrationTest(unittest.TestCase):
    def test_tiny_local_qwen_runs_greedy_generation_without_tool_execution(self) -> None:
        with TemporaryDirectory() as directory:
            snapshot = Path(directory)
            config = Qwen3Config(
                vocab_size=64,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                max_position_embeddings=64,
                tie_word_embeddings=True,
                attention_dropout=0.0,
                eos_token_id=2,
                pad_token_id=0,
            )
            model = Qwen3ForCausalLM(config)
            model.save_pretrained(snapshot, safe_serialization=True)
            del model

            verified = VerifiedModelSnapshot(
                source=DEFAULT_SOURCE,
                file_paths={},
                snapshot_path=snapshot,
                remote_metadata_verified=False,
            )
            task = When2ToolTask(
                id=11001,
                difficulty="easy",
                multi_step=False,
                instruction="Synthetic arithmetic task.",
                env_name="CalculatorEnv",
                tools=("evaluate_expression", "get_last_result", "clear_last_result"),
                parameters={},
                answer="40",
                steps=(),
                tags=("calculator", "single_round"),
            )
            loader_calls = []

            def loader(path, **kwargs):
                loader_calls.append({"path": path, **kwargs})
                return AutoModelForCausalLM.from_pretrained(path, **kwargs)

            with patch.multiple(
                "agent_tool_reliability.models.qwen3_generation",
                MAX_NEW_TOKENS=2,
                EXPECTED_EOS_TOKEN_IDS=(2,),
                EXPECTED_PAD_TOKEN_ID=0,
            ), patch(
                "agent_tool_reliability.evaluation.label_protocol.MAX_NEW_TOKENS",
                2,
            ):
                run = run_qwen_label_generation(
                    verified=verified,
                    tokenizer=_SyntheticGenerationTokenizer(),
                    tasks=(task,),
                    source_semantic_hashes={11001: task_sha256(task)},
                    selection=RuntimeSelection(
                        device="cpu", dtype="float32", reason="mps_not_available"
                    ),
                    expected_parameter_count=None,
                    model_loader=loader,
                )

            observation = run.observations[0]
            self.assertEqual(observation.status, "unresolved")
            self.assertIsNone(observation.derived_tool_necessary)
            self.assertEqual(observation.executed_tool_calls, 0)
            self.assertEqual(len(observation.rounds), 1)
            self.assertEqual(observation.rounds[0].finish_reason, "length_limit")
            self.assertFalse(observation.rounds[0].scores_returned)
            self.assertFalse(observation.rounds[0].logits_returned)
            self.assertFalse(observation.rounds[0].hidden_states_returned)
            self.assertFalse(observation.rounds[0].attentions_returned)
            self.assertEqual(len(loader_calls), 1)
            self.assertNotIn("device_map", loader_calls[0])
            self.assertNotIn("low_cpu_mem_usage", loader_calls[0])
            self.assertIs(loader_calls[0]["local_files_only"], True)
            self.assertIs(loader_calls[0]["trust_remote_code"], False)
            self.assertIs(loader_calls[0]["use_safetensors"], True)


if __name__ == "__main__":
    unittest.main()
