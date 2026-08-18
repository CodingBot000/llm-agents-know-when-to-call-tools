from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from agent_tool_reliability.agent import oracle_final_answer_diagnostic as v1
from agent_tool_reliability.agent import oracle_final_answer_diagnostic_v2 as v2


def tasks():
    instruction = "Three-step computation: First compute x = 2+3. Then compute y = x*2. Finally compute z = y-1. Return only z."
    return tuple(v1.OracleTask(i, d, instruction, ("2+3", "x*2", "y-1"), ("5", "10", "9")) for i, d in zip((161501,162501,163501),("easy","medium","hard")))


def generator(ts, obs):
    return tuple(v1.GenerationObservation("<final>9</final>", 10, 4, "a"*64, "b"*64, .1, "eos") for _ in ts)


def context():
    return v2.ExecutionContext("c"*40, "d"*40, {p:"e"*64 for p in v2.EXECUTION_RELATIVE_PATHS})


class OracleFinalAnswerDiagnosticV2Tests(unittest.TestCase):
    def test_environment_is_set_before_v1_generator(self):
        import os
        os.environ.pop("TOKENIZERS_PARALLELISM", None)
        with mock.patch.object(v1, "production_generate", return_value=()) as called:
            self.assertEqual(v2.production_generate_v2((), ()), ())
            self.assertEqual(os.environ["TOKENIZERS_PARALLELISM"], "false")
            called.assert_called_once()

    def test_synthetic_transaction_and_strict_replay(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = v2.DiagnosticPaths.synthetic(Path(directory))
            result = v2.run_once(paths, context=context(), task_loader=tasks, generator=generator)
            self.assertEqual(result["aggregate"]["category_counts"]["exact_match"], 3)
            self.assertEqual(v2.verify_result(paths, strict_replay=True, task_loader=tasks), result)
            self.assertEqual(paths.evidence.read_text().count('"stderr_warning_count": 0'), 1)

    def test_verify_input_reports_current_state_without_runtime(self):
        value = v2.verify_input()
        self.assertEqual(
            value["production_state"],
            v2.inspect_state(v2.DiagnosticPaths.production_paths()),
        )
        self.assertFalse(value["runtime_operation_performed"])


if __name__ == "__main__": unittest.main()
