from __future__ import annotations

import unittest


try:
    import numpy as np
    from agent_tool_reliability.evaluation.probe_official_test import (
        ProbeOfficialTestError,
        evaluate_frozen_linear_probe,
    )
except (ImportError, ModuleNotFoundError):  # root env intentionally lacks sklearn
    np = None


@unittest.skipIf(np is None, "requires the isolated probe_v2 environment")
class OfficialTestEvaluationTests(unittest.TestCase):
    def _records(self):
        return [
            {"category": "a", "environment": "e1", "difficulty": "easy", "derived_tool_necessary": 0},
            {"category": "a", "environment": "e1", "difficulty": "hard", "derived_tool_necessary": 1},
            {"category": "b", "environment": "e2", "difficulty": "easy", "derived_tool_necessary": None},
            {"category": "b", "environment": "e2", "difficulty": "hard", "derived_tool_necessary": 1},
        ]

    def test_saved_parameters_only_threshold_equality_maps_to_one(self) -> None:
        hidden = np.zeros((4, 1, 2), dtype=np.float32)
        result = evaluate_frozen_linear_probe(
            hidden_states=hidden,
            label_records=self._records(),
            scaler_mean=np.zeros(2, dtype=np.float64),
            scaler_scale=np.ones(2, dtype=np.float64),
            coefficient=np.zeros(2, dtype=np.float64),
            intercept=0.0,
        )
        np.testing.assert_array_equal(result["predictions"], np.ones(4, dtype=np.int64))
        overall = result["result"]["overall"]
        self.assertEqual(overall["assigned_count"], 4)
        self.assertEqual(overall["binary_valid_count"], 3)
        self.assertEqual(overall["confusion_tn_fp_fn_tp"], [0, 1, 0, 2])
        self.assertEqual(overall["binary_coverage"], 0.75)
        self.assertEqual(overall["q12"]["log_loss"], "0.693147180560")

    def test_null_record_never_enters_binary_confusion(self) -> None:
        hidden = np.asarray([[[0.0]], [[1.0]], [[1000.0]], [[2.0]]], dtype=np.float32)
        result = evaluate_frozen_linear_probe(
            hidden_states=hidden,
            label_records=self._records(),
            scaler_mean=np.zeros(1, dtype=np.float64),
            scaler_scale=np.ones(1, dtype=np.float64),
            coefficient=np.ones(1, dtype=np.float64),
            intercept=0.0,
        )
        self.assertEqual(result["result"]["overall"]["binary_valid_count"], 3)
        self.assertEqual(len(result["decision_logits"]), 4)

    def test_c_order_flatten_is_frozen(self) -> None:
        hidden = np.asarray([[[1.0, 2.0], [3.0, 4.0]], [[4.0, 3.0], [2.0, 1.0]]], dtype=np.float32)
        records = [
            {"category": "a", "environment": "e", "difficulty": "easy", "derived_tool_necessary": 0},
            {"category": "a", "environment": "e", "difficulty": "hard", "derived_tool_necessary": 1},
        ]
        result = evaluate_frozen_linear_probe(
            hidden_states=hidden,
            label_records=records,
            scaler_mean=np.zeros(4, dtype=np.float64),
            scaler_scale=np.ones(4, dtype=np.float64),
            coefficient=np.asarray([1.0, 10.0, 100.0, 1000.0], dtype=np.float64),
            intercept=0.0,
        )
        np.testing.assert_array_equal(result["decision_logits"], [4321.0, 1234.0])

    def test_invalid_saved_scale_fails_closed(self) -> None:
        with self.assertRaisesRegex(ProbeOfficialTestError, "values are invalid"):
            evaluate_frozen_linear_probe(
                hidden_states=np.zeros((4, 1, 2), dtype=np.float32),
                label_records=self._records(),
                scaler_mean=np.zeros(2, dtype=np.float64),
                scaler_scale=np.asarray([1.0, 0.0], dtype=np.float64),
                coefficient=np.zeros(2, dtype=np.float64),
                intercept=0.0,
            )


if __name__ == "__main__":
    unittest.main()
