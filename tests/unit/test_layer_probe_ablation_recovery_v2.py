from __future__ import annotations

from copy import deepcopy
import hashlib
from types import SimpleNamespace
import unittest
from unittest import mock

try:
    from agent_tool_reliability.models import (
        layer_probe_ablation_recovery_v2 as recovery,
    )
except ModuleNotFoundError as error:  # root lock intentionally excludes probe stack
    raise unittest.SkipTest("requires the locked environments/probe_v2 runtime") from error


class LayerProbeAblationRecoveryV2UnitTests(unittest.TestCase):
    def test_git_and_content_hash_validators_are_disjoint(self) -> None:
        self.assertEqual(recovery._require_sha1("a" * 40, "git"), "a" * 40)
        self.assertEqual(recovery._require_sha256("b" * 64, "file"), "b" * 64)
        with self.assertRaisesRegex(
            recovery.LayerProbeAblationRecoveryError, "40-hex Git SHA-1"
        ):
            recovery._require_sha1("a" * 64, "git")
        with self.assertRaisesRegex(
            recovery.LayerProbeAblationRecoveryError, "64-hex SHA-256"
        ):
            recovery._require_sha256("b" * 40, "file")

    def test_corrected_original_provenance_accepts_git_sha1_only(self) -> None:
        payloads = {
            relative: f"synthetic:{relative}".encode("utf-8")
            for relative in recovery.original.RUNNER_RELATIVE_PATHS
        }
        value = recovery._with_semantic(
            {
                "implementation_files": [
                    {
                        "file_sha256": hashlib.sha256(payloads[relative]).hexdigest(),
                        "relative_path": relative,
                        "size_bytes": len(payloads[relative]),
                    }
                    for relative in recovery.original.RUNNER_RELATIVE_PATHS
                ],
                "preregistration_commit_sha": (
                    recovery.original.PREREGISTRATION_COMMIT
                ),
                "preregistration_tree_sha": recovery.original.PREREGISTRATION_TREE,
                "runner_commit_sha": recovery.failure.RUNNER_COMMIT,
                "runner_tree_sha": recovery.failure.RUNNER_TREE,
                "status_at_attempt_start": "clean",
            }
        )

        def git_text(_root, arguments):
            revision = arguments[-1]
            if revision == (
                f"{recovery.original.PREREGISTRATION_COMMIT}^{{tree}}"
            ):
                return recovery.original.PREREGISTRATION_TREE
            if revision == f"{recovery.failure.RUNNER_COMMIT}^{{tree}}":
                return recovery.failure.RUNNER_TREE
            raise AssertionError(f"unexpected Git lookup: {arguments}")

        with mock.patch.object(
            recovery.original, "_git_text", side_effect=git_text
        ), mock.patch.object(
            recovery.original,
            "_run_git",
            return_value=SimpleNamespace(returncode=0),
        ), mock.patch.object(
            recovery.original,
            "_git_file_bytes",
            side_effect=lambda _root, _commit, relative: payloads[relative],
        ):
            recovery.corrected_validate_original_execution_provenance(value)

        forged = deepcopy(value)
        forged["runner_commit_sha"] = "f" * 64
        forged["semantic_sha256"] = recovery._semantic(forged)
        with self.assertRaisesRegex(
            recovery.LayerProbeAblationRecoveryError, "40-hex Git SHA-1"
        ):
            recovery.corrected_validate_original_execution_provenance(forged)

    def test_attempt_marker_requires_exact_contract_and_boundary(self) -> None:
        context = recovery.RecoveryExecutionContext(
            contract_value=recovery.verify_recovery_contract_snapshot(),
            runtime_identity={"runtime": "synthetic"},
            recovery_provenance={"provenance": "synthetic"},
        )
        value = recovery._attempt_value(
            context,
            {"attempt": "a" * 64, "checkpoint": "b" * 64, "report": "c" * 64},
        )
        recovery._validate_attempt(value)

        forged = deepcopy(value)
        forged["contract"]["scope"] = "expanded"
        forged["semantic_sha256"] = recovery._semantic(forged)
        with self.assertRaisesRegex(
            recovery.LayerProbeAblationRecoveryError, "marker differs"
        ):
            recovery._validate_attempt(forged)

        forged = deepcopy(value)
        forged["new_policy"] = True
        forged["semantic_sha256"] = recovery._semantic(forged)
        with self.assertRaisesRegex(
            recovery.LayerProbeAblationRecoveryError, "keys differ"
        ):
            recovery._validate_attempt(forged)

    def test_recovery_report_rejects_algorithm_or_claim_expansion(self) -> None:
        context = recovery.RecoveryExecutionContext(
            contract_value=recovery.verify_recovery_contract_snapshot(),
            runtime_identity={"runtime": "synthetic"},
            recovery_provenance={"provenance": "synthetic"},
        )
        original_summary = recovery.OriginalBundleSummary(
            marker_sha256="a" * 64,
            checkpoint_sha256="b" * 64,
            checkpoint_size_bytes=1,
            checkpoint_semantic_sha256="c" * 64,
            report_sha256="d" * 64,
            report_size_bytes=2,
            report_semantic_sha256="e" * 64,
        )
        marker_reference = {
            "file_sha256": "f" * 64,
            "relative_path": "synthetic/attempt.v2.json",
            "semantic_sha256": "0" * 64,
            "size_bytes": 3,
        }
        value = recovery.build_recovery_report(
            context=context,
            marker_reference=marker_reference,
            original_summary=original_summary,
        )
        recovery._validate_recovery_report(value)

        forged = deepcopy(value)
        forged["corrected_validation"]["content_and_semantic_digest"] = (
            "sha1-lowercase-40hex"
        )
        forged["semantic_sha256"] = recovery._semantic(forged)
        with self.assertRaisesRegex(
            recovery.LayerProbeAblationRecoveryError, "report envelope differs"
        ):
            recovery._validate_recovery_report(forged)

        forged = deepcopy(value)
        forged["boundaries"]["result_claim_accepted_by_recovery_alone"] = True
        forged["semantic_sha256"] = recovery._semantic(forged)
        with self.assertRaisesRegex(
            recovery.LayerProbeAblationRecoveryError, "report envelope differs"
        ):
            recovery._validate_recovery_report(forged)


if __name__ == "__main__":
    unittest.main()
