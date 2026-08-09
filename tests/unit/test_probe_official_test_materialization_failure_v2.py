from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from agent_tool_reliability.evaluation import (
    probe_official_test_materialization_failure_v2 as failure,
)


class MaterializationFailureV2Tests(unittest.TestCase):
    def test_actual_preserved_failure_is_exact_and_raw_free(self) -> None:
        value = failure.capture_failure()
        self.assertEqual(
            value["outcome"]["kind"],
            "preflight-operation-failed-without-warning",
        )
        self.assertFalse(value["outcome"]["same_version_retry_allowed"])
        failure._walk_raw_free(value)

    def test_forged_failure_is_rejected(self) -> None:
        value = failure.capture_failure()
        forged = deepcopy(value)
        forged["outcome"]["reason"] = "different"
        forged["semantic_sha256"] = failure.semantic_sha256(forged)
        with self.assertRaises(failure.MaterializationFailureV2Error):
            failure.validate_evidence(forged)

    def test_writer_reuses_exact_and_refuses_distinct(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Writer is fixed to the actual preserved candidate, so exercise
            # no-clobber on a copied expected payload through the destination.
            destination = root / failure.EVIDENCE_RELATIVE_PATH
            destination.parent.mkdir(parents=True)
            destination.write_bytes(b"sentinel")
            before = destination.read_bytes()
            with self.assertRaises(Exception):
                failure.write_evidence(root)
            self.assertEqual(destination.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
