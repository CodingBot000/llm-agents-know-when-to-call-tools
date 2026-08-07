from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

from agent_tool_reliability.datasets.when2tool import When2ToolTask
from agent_tool_reliability.models.provenance import DEFAULT_SOURCE, VerifiedModelSnapshot
from agent_tool_reliability.models.qwen3 import run_forward_smoke
from agent_tool_reliability.utils.runtime import RuntimeSelection


class _SyntheticTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        if kwargs.get("return_tensors") == "pt":
            return {
                "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long),
                "attention_mask": torch.ones((1, 4), dtype=torch.long),
            }
        return {"input_ids": [1, 2, 3, 4], "attention_mask": [1, 1, 1, 1]}


class Qwen3ForwardSmokeIntegrationTest(unittest.TestCase):
    def test_tiny_safe_model_runs_cpu_forward_without_generation_or_hidden_states(self) -> None:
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
                id=1,
                difficulty="easy",
                multi_step=False,
                instruction="Synthetic forward input.",
                env_name="CalculatorEnv",
                tools=("evaluate_expression",),
                parameters={},
                answer="0",
                steps=(),
                tags=("synthetic",),
            )
            loader_calls = []

            def model_loader(path, **kwargs):
                loader_calls.append({"path": path, **kwargs})
                return AutoModelForCausalLM.from_pretrained(path, **kwargs)

            summary = run_forward_smoke(
                verified=verified,
                tokenizer=_SyntheticTokenizer(),
                task=task,
                selection=RuntimeSelection(
                    device="cpu", dtype="float32", reason="synthetic_test"
                ),
                expected_vocab_size=64,
                expected_parameter_count=None,
                model_loader=model_loader,
            )

            self.assertEqual(summary.input_shape, (1, 4))
            self.assertEqual(summary.logits_shape, (1, 1, 64))
            self.assertTrue(summary.last_token_logits_finite)
            self.assertFalse(summary.hidden_states_requested)
            self.assertFalse(summary.hidden_states_returned)
            self.assertFalse(summary.cache_returned)
            self.assertFalse(summary.generation_performed)
            self.assertTrue(summary.input_output_embeddings_tied)
            self.assertEqual(summary.parameter_devices, ("cpu",))
            self.assertEqual(summary.floating_parameter_dtypes, ("float32",))
            self.assertTrue(all(value == 0 for value in summary.loading_info_counts.values()))
            self.assertEqual(len(loader_calls), 1)
            self.assertNotIn("device_map", loader_calls[0])
            self.assertNotIn("low_cpu_mem_usage", loader_calls[0])
            self.assertIs(loader_calls[0]["local_files_only"], True)
            self.assertIs(loader_calls[0]["trust_remote_code"], False)
            self.assertIs(loader_calls[0]["use_safetensors"], True)
            self.assertEqual(loader_calls[0]["torch_dtype"], torch.float32)


if __name__ == "__main__":
    unittest.main()
