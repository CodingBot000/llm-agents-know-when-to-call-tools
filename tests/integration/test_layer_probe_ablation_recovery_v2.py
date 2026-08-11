from __future__ import annotations

import contextlib
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

try:
    from agent_tool_reliability.evaluation import (
        layer_probe_ablation_contract as original_contract,
    )
    from agent_tool_reliability.evaluation import unified_eval_harness as raw_free
    from agent_tool_reliability.models import layer_probe_ablation as original
    from agent_tool_reliability.models import (
        layer_probe_ablation_recovery_v2 as recovery,
    )
    from scripts import recover_layer_probe_ablation_v2 as cli
    from tests.unit.test_layer_probe_ablation_runner import (
        synthetic_dataset,
        synthetic_policy,
    )
except ModuleNotFoundError as error:  # root lock intentionally excludes probe stack
    raise unittest.SkipTest("requires the locked environments/probe_v2 runtime") from error


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/recover_layer_probe_ablation_v2.py"


def original_context() -> original.LayerProbeExecutionContext:
    value = original_contract.verify_contract_file()
    return original.LayerProbeExecutionContext(
        contract_value=value,
        runtime_identity={"runtime": "synthetic-original"},
        execution_provenance={"provenance": "synthetic-original"},
    )


def recovery_context() -> recovery.RecoveryExecutionContext:
    value = recovery.verify_recovery_contract_snapshot()
    return recovery.RecoveryExecutionContext(
        contract_value=value,
        runtime_identity={"runtime": "synthetic-recovery"},
        recovery_provenance={"provenance": "synthetic-recovery"},
    )


def prepare_original_bundle(
    root: Path,
    *,
    hidden_size: int = 8,
) -> tuple[
    original.LayerProbeArtifactPaths,
    original.LayerProbeAblationPolicy,
    object,
]:
    policy = synthetic_policy(hidden_size=hidden_size)
    dataset = synthetic_dataset(policy)
    paths = original.LayerProbeArtifactPaths.synthetic(root)
    result = original.run_synthetic_ablation_transaction(
        paths=paths,
        context=original_context(),
        dataset_loader=lambda: dataset,
        policy=policy,
    )
    if result.action != "run":
        raise AssertionError("synthetic original bundle was not freshly produced")
    paths.tracked_evidence.unlink()
    return paths, policy, dataset


def original_file_state(
    paths: original.LayerProbeArtifactPaths,
) -> dict[str, tuple[str, int, int, int]]:
    result: dict[str, tuple[str, int, int, int]] = {}
    for name, path in {
        "attempt": paths.final_marker,
        "checkpoint": paths.final_checkpoint,
        "report": paths.final_report,
    }.items():
        stat = path.stat(follow_symlinks=False)
        result[name] = (
            recovery.sha256_file(path),
            stat.st_ino,
            stat.st_mtime_ns,
            stat.st_size,
        )
    return result


class LayerProbeAblationRecoveryV2TransactionTests(unittest.TestCase):
    def test_marker_precedes_metric_read_and_original_bundle_stays_immutable(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original_paths, policy, dataset = prepare_original_bundle(root)
            recovery_paths = recovery.RecoveryArtifactPaths.synthetic(root)
            before = original_file_state(original_paths)
            observations: list[str] = []

            def verifier(**kwargs):
                self.assertTrue(recovery_paths.candidate_marker.is_file())
                marker = json.loads(
                    recovery_paths.candidate_marker.read_text(encoding="utf-8")
                )
                self.assertEqual(marker["status"], "aggregate_read_boundary_armed")
                observations.append("metrics-read-after-marker")
                return recovery.verify_original_bundle_corrected(**kwargs)

            with mock.patch.object(
                original,
                "fit_layer_probes",
                side_effect=AssertionError("recovery must not fit"),
            ), mock.patch.object(
                original,
                "rebuild_layer_probe_run_without_fit",
                side_effect=AssertionError("recovery must not rescore"),
            ):
                result = recovery.run_synthetic_recovery_transaction(
                    recovery_paths=recovery_paths,
                    original_paths=original_paths,
                    context=recovery_context(),
                    policy=policy,
                    structural_verifier=verifier,
                )
                verified = recovery.verify_recovered_evidence_structural(
                    recovery_paths=recovery_paths,
                    original_paths=original_paths,
                    policy=policy,
                    require_production=False,
                )

            self.assertEqual(result.action, "run")
            self.assertTrue(result.metric_values_read)
            self.assertFalse(result.source_tensor_loaded)
            self.assertFalse(result.fit_or_score_recalculated)
            self.assertEqual(observations, ["metrics-read-after-marker"])
            self.assertEqual(before, original_file_state(original_paths))
            self.assertEqual(result.evidence, verified)
            self.assertFalse(recovery_paths.candidate_bundle.exists())
            self.assertEqual(
                {item.name for item in recovery_paths.final_bundle.iterdir()},
                {recovery.ATTEMPT_FILE_NAME, recovery.REPORT_FILE_NAME},
            )
            evidence = json.loads(
                recovery_paths.tracked_result_evidence.read_text(encoding="utf-8")
            )
            raw_free._scan_raw_free(evidence)
            self.assertEqual(evidence["status"], "structurally_recovered")
            self.assertEqual(len(evidence["representation_metrics"]), 2)
            self.assertFalse(
                evidence["boundaries"][
                    "representation_or_hyperparameter_winner_selected"
                ]
            )

            with mock.patch.object(
                original,
                "fit_layer_probes",
                side_effect=AssertionError("strict replay must not fit"),
            ):
                replayed = recovery.strict_replay_recovered_result(
                    recovery_paths=recovery_paths,
                    original_paths=original_paths,
                    dataset=dataset,
                    policy=policy,
                    require_production=False,
                )
            self.assertEqual(replayed, result.evidence.original_bundle)

    def test_final_only_window_recovers_evidence_without_fit_or_rescore(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original_paths, policy, _dataset = prepare_original_bundle(root)
            recovery_paths = recovery.RecoveryArtifactPaths.synthetic(root)
            first = recovery.run_synthetic_recovery_transaction(
                recovery_paths=recovery_paths,
                original_paths=original_paths,
                context=recovery_context(),
                policy=policy,
            )
            recovery_paths.tracked_result_evidence.unlink()
            marker_before = recovery.sha256_file(recovery_paths.final_marker)
            report_before = recovery.sha256_file(recovery_paths.final_report)

            with mock.patch.object(
                original,
                "fit_layer_probes",
                side_effect=AssertionError("final-only recovery must not fit"),
            ), mock.patch.object(
                original,
                "rebuild_layer_probe_run_without_fit",
                side_effect=AssertionError("final-only recovery must not rescore"),
            ):
                recovered = recovery.run_recovery_transaction(
                    recovery_paths=recovery_paths,
                    original_paths=original_paths,
                    context=None,
                    policy=policy,
                    require_production=False,
                )

            self.assertEqual(first.action, "run")
            self.assertEqual(recovered.action, "finalize_evidence")
            self.assertEqual(
                recovery.sha256_file(recovery_paths.final_marker), marker_before
            )
            self.assertEqual(
                recovery.sha256_file(recovery_paths.final_report), report_before
            )

    def test_failure_after_marker_is_preserved_and_blocks_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original_paths, policy, _dataset = prepare_original_bundle(root)
            recovery_paths = recovery.RecoveryArtifactPaths.synthetic(root)
            before = original_file_state(original_paths)

            def fail_after_marker(**_kwargs):
                self.assertTrue(recovery_paths.candidate_marker.is_file())
                raise RuntimeError("synthetic corrected-verifier crash")

            with self.assertRaisesRegex(RuntimeError, "corrected-verifier crash"):
                recovery.run_synthetic_recovery_transaction(
                    recovery_paths=recovery_paths,
                    original_paths=original_paths,
                    context=recovery_context(),
                    policy=policy,
                    structural_verifier=fail_after_marker,
                )
            self.assertTrue(recovery_paths.candidate_marker.is_file())
            self.assertFalse(recovery_paths.final_bundle.exists())
            self.assertFalse(recovery_paths.tracked_result_evidence.exists())
            self.assertEqual(before, original_file_state(original_paths))
            with self.assertRaisesRegex(
                recovery.LayerProbeAblationRecoveryError,
                "blocks same-version retry",
            ):
                recovery.run_synthetic_recovery_transaction(
                    recovery_paths=recovery_paths,
                    original_paths=original_paths,
                    context=recovery_context(),
                    policy=policy,
                )

    def test_tampered_recovered_evidence_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original_paths, policy, _dataset = prepare_original_bundle(root)
            recovery_paths = recovery.RecoveryArtifactPaths.synthetic(root)
            recovery.run_synthetic_recovery_transaction(
                recovery_paths=recovery_paths,
                original_paths=original_paths,
                context=recovery_context(),
                policy=policy,
            )
            evidence = json.loads(
                recovery_paths.tracked_result_evidence.read_text(encoding="utf-8")
            )
            forged = deepcopy(evidence)
            forged["scientific_role"] = "winner_selection"
            forged["semantic_sha256"] = recovery._semantic(forged)
            recovery_paths.tracked_result_evidence.write_bytes(
                recovery._json_bytes(forged)
            )
            with self.assertRaisesRegex(
                recovery.LayerProbeAblationRecoveryError,
                "content differs",
            ):
                recovery.verify_recovered_evidence_structural(
                    recovery_paths=recovery_paths,
                    original_paths=original_paths,
                    policy=policy,
                    require_production=False,
                )

    def test_recovery_marker_is_bound_to_all_three_original_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original_paths, policy, _dataset = prepare_original_bundle(root)
            recovery_paths = recovery.RecoveryArtifactPaths.synthetic(root)
            result = recovery.run_synthetic_recovery_transaction(
                recovery_paths=recovery_paths,
                original_paths=original_paths,
                context=recovery_context(),
                policy=policy,
            )
            marker = json.loads(
                recovery_paths.final_marker.read_text(encoding="utf-8")
            )
            marker["original_bundle_file_sha256"]["report"] = "0" * 64
            marker["semantic_sha256"] = recovery._semantic(marker)
            recovery_paths.final_marker.write_bytes(recovery._json_bytes(marker))

            report = json.loads(
                recovery_paths.final_report.read_text(encoding="utf-8")
            )
            report["attempt_marker"] = recovery._file_reference(
                recovery_paths.final_marker,
                root=recovery_paths.project_root,
                semantic=marker["semantic_sha256"],
            )
            report["semantic_sha256"] = recovery._semantic(report)
            recovery_paths.final_report.write_bytes(recovery._json_bytes(report))

            with self.assertRaisesRegex(
                recovery.LayerProbeAblationRecoveryError,
                "marker original bundle hashes differ",
            ):
                recovery.verify_recovery_bundle(
                    paths=recovery_paths,
                    context=None,
                    original_summary=result.evidence.original_bundle,
                    require_production=False,
                )


class LayerProbeAblationRecoveryV2CliTests(unittest.TestCase):
    def test_fresh_cli_import_does_not_load_numeric_stack(self) -> None:
        code = f"""
import importlib.util, json, sys
p={str(SCRIPT)!r}
s=importlib.util.spec_from_file_location('isolated_layer_recovery_cli', p)
m=importlib.util.module_from_spec(s)
sys.modules[s.name]=m
s.loader.exec_module(m)
print(json.dumps({{name: name in sys.modules for name in (
    'numpy', 'safetensors', 'sklearn', 'scipy'
)}}))
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(
            json.loads(result.stdout),
            {
                "numpy": False,
                "safetensors": False,
                "sklearn": False,
                "scipy": False,
            },
        )

    def test_offline_environment_and_confirmation_gates_precede_loader(self) -> None:
        loaded = False

        def loader():
            nonlocal loaded
            loaded = True
            raise AssertionError("API loader must remain gated")

        with self.assertRaises(SystemExit):
            cli.main(["verify-input"], api_loader=loader)
        self.assertFalse(loaded)
        with mock.patch.dict(
            os.environ, cli.REQUIRED_PROCESS_ENVIRONMENT, clear=True
        ):
            with self.assertRaises(SystemExit):
                cli.main(
                    ["recover-evidence", "--offline"], api_loader=loader
                )
            with self.assertRaises(SystemExit):
                cli.main(
                    ["verify", "--offline", "--confirm-recovery"],
                    api_loader=loader,
                )
        self.assertFalse(loaded)

        missing = dict(cli.REQUIRED_PROCESS_ENVIRONMENT)
        missing.pop("PYTHONHASHSEED")
        with mock.patch.dict(os.environ, missing, clear=True):
            with self.assertRaises(SystemExit):
                cli.main(["verify-input", "--offline"], api_loader=loader)
        self.assertFalse(loaded)

    def test_verify_input_summary_is_metadata_only(self) -> None:
        api = SimpleNamespace(
            namespace="synthetic-recovery",
            error=recovery.LayerProbeAblationRecoveryError,
            verify_input=lambda _root: {
                "contract_file_sha256": "a" * 64,
                "contract_semantic_sha256": "b" * 64,
                "recovery_provenance": {"recovery_commit_sha1": "c" * 40},
                "resume_action": "start",
            },
        )
        output = StringIO()
        with mock.patch.dict(
            os.environ, cli.REQUIRED_PROCESS_ENVIRONMENT, clear=True
        ), contextlib.redirect_stdout(output):
            result = cli.main(
                ["verify-input", "--offline"], api_loader=lambda: api
            )
        self.assertEqual(result, 0)
        payload = json.loads(output.getvalue())
        self.assertEqual(payload["action"], "verified-input-metadata-only")
        self.assertEqual(payload["resume_action"], "start")
        self.assertFalse(payload["metric_values_read"])
        self.assertFalse(payload["source_tensor_loaded"])
        self.assertFalse(payload["fit_performed"])
        self.assertFalse(payload["score_or_metric_recalculated"])
        self.assertFalse(payload["production_command_retried"])

    def test_strict_replay_summary_distinguishes_no_fit_from_rescore(self) -> None:
        original_summary = SimpleNamespace(
            checkpoint_semantic_sha256="a" * 64,
            checkpoint_sha256="b" * 64,
            checkpoint_size_bytes=1,
            marker_sha256="c" * 64,
            report_semantic_sha256="d" * 64,
            report_sha256="e" * 64,
            report_size_bytes=2,
        )
        api = SimpleNamespace(
            namespace="synthetic-recovery",
            error=recovery.LayerProbeAblationRecoveryError,
            strict_replay=lambda _root: original_summary,
        )
        output = StringIO()
        with mock.patch.dict(
            os.environ, cli.REQUIRED_PROCESS_ENVIRONMENT, clear=True
        ), contextlib.redirect_stdout(output):
            result = cli.main(
                ["strict-replay", "--offline"], api_loader=lambda: api
            )
        self.assertEqual(result, 0)
        payload = json.loads(output.getvalue())
        self.assertTrue(payload["strict_replay_performed"])
        self.assertTrue(payload["source_tensor_loaded"])
        self.assertFalse(payload["fit_performed"])
        self.assertTrue(payload["score_or_metric_recalculated"])


if __name__ == "__main__":
    unittest.main()
