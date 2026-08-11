from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from agent_tool_reliability.evaluation import (
    cross_benchmark_divergence_failure as failure,
)


def _result() -> dict[str, object]:
    return {
        "analysis": {},
        "boundaries": deepcopy(failure.EXPECTED_BOUNDARIES),
        "contract": {
            "execution": {
                "execution_commit": failure.EXPECTED_EXECUTION_COMMIT,
                "execution_tree": failure.EXPECTED_EXECUTION_TREE,
                "runner_source_files": deepcopy(
                    failure.EXPECTED_RUNNER_SOURCE_HASHES
                ),
            },
            "file_sha256": failure.EXPECTED_CONTRACT_FILE_SHA256,
            "preregistration_commit": failure.EXPECTED_PREREGISTRATION_COMMIT,
            "semantic_sha256": failure.EXPECTED_CONTRACT_SEMANTIC_SHA256,
        },
        "scope": "phase11-cross-benchmark-risk-aware-divergence-v1-result",
        "semantic_sha256": failure.EXPECTED_RESULT_SEMANTIC_SHA256,
        "sources": {},
        "status": "complete",
    }


def _write_fixture(root: Path) -> tuple[failure.FailurePaths, dict[str, dict[str, object]]]:
    result_json = root / failure.RESULT_JSON_RELATIVE_PATH
    result_markdown = root / failure.RESULT_MARKDOWN_RELATIVE_PATH
    evidence = root / failure.FAILURE_EVIDENCE_RELATIVE_PATH
    result_json.parent.mkdir(parents=True)
    evidence.parent.mkdir(parents=True)
    result_json.write_text(json.dumps(_result()), encoding="utf-8")
    result_markdown.write_bytes(b"preserved aggregate report\n")
    expected = {
        failure.RESULT_JSON_RELATIVE_PATH: {
            "file_sha256": hashlib.sha256(result_json.read_bytes()).hexdigest(),
            "size_bytes": result_json.stat().st_size,
        },
        failure.RESULT_MARKDOWN_RELATIVE_PATH: {
            "file_sha256": hashlib.sha256(result_markdown.read_bytes()).hexdigest(),
            "size_bytes": result_markdown.stat().st_size,
        },
    }
    return failure.FailurePaths(root, result_json, result_markdown, evidence), expected


class CrossBenchmarkDivergenceFailureTests(unittest.TestCase):
    def test_diagnosis_fixes_same_set_but_different_order(self) -> None:
        value = failure._build_failure_evidence(_result())
        diagnosis = value["diagnosis"]
        self.assertTrue(diagnosis["same_key_set"])
        self.assertFalse(diagnosis["same_tuple"])
        self.assertFalse(diagnosis["downstream_git_tree_or_blob_checks_reached"])
        self.assertFalse(diagnosis["downstream_result_recomputation_reached"])
        self.assertFalse(value["attempt"]["result_claim_accepted"])

    def test_preserved_result_hash_drift_is_rejected(self) -> None:
        with TemporaryDirectory() as directory:
            paths, expected = _write_fixture(Path(directory))
            failure._validate_preserved_results(
                paths, expected_files=expected, require_production=False
            )
            paths.result_markdown.write_bytes(b"changed\n")
            with self.assertRaisesRegex(
                failure.CrossBenchmarkDivergenceFailureError,
                "preserved result bytes differ",
            ):
                failure._validate_preserved_results(
                    paths, expected_files=expected, require_production=False
                )

    def test_envelope_tamper_and_source_order_match_are_rejected(self) -> None:
        altered = _result()
        altered["status"] = "verified"
        with self.assertRaisesRegex(
            failure.CrossBenchmarkDivergenceFailureError, "envelope"
        ):
            failure._validate_result_envelope(altered)
        reordered = _result()
        source_hashes = reordered["contract"]["execution"]["runner_source_files"]
        reordered["contract"]["execution"]["runner_source_files"] = {
            key: source_hashes[key]
            for key in failure.EXPECTED_PREREGISTERED_SOURCE_ORDER
        }
        with self.assertRaisesRegex(
            failure.CrossBenchmarkDivergenceFailureError, "key order"
        ):
            failure._validate_result_envelope(reordered)

    def test_failure_evidence_is_raw_free_and_semantically_bound(self) -> None:
        value = failure._build_failure_evidence(_result())
        self.assertEqual(value["semantic_sha256"], failure._semantic_sha256(value))
        failure._scan_raw_free(value)
        with self.assertRaisesRegex(
            failure.CrossBenchmarkDivergenceFailureError, "forbidden"
        ):
            failure._scan_raw_free({"nested": {"predictions": [1]}})

    def test_fixed_writer_rejects_override_and_preserves_distinct_bytes(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            expected = root / "manifest" / "failure.json"
            expected.parent.mkdir()
            override = root / "other.json"
            with self.assertRaisesRegex(
                failure.CrossBenchmarkDivergenceFailureError, "fixed"
            ):
                failure._publish_failure_evidence(
                    override, b"fixed\n", root=root, expected_path=expected
                )
            expected.write_bytes(b"competing\n")
            with self.assertRaisesRegex(
                failure.CrossBenchmarkDivergenceFailureError, "overwrite"
            ):
                failure._publish_failure_evidence(
                    expected, b"fixed\n", root=root, expected_path=expected
                )
            self.assertEqual(expected.read_bytes(), b"competing\n")

    def test_round_trip_verifier_preserves_result_file_identity(self) -> None:
        with TemporaryDirectory() as directory:
            paths, expected_files = _write_fixture(Path(directory))
            result, before = failure._validate_preserved_results(
                paths, expected_files=expected_files, require_production=False
            )
            evidence = failure._build_failure_evidence(result)
            paths.failure_evidence.write_bytes(failure._pretty_json_bytes(evidence))
            summary = failure._verify_failure_evidence_at(
                paths, expected_files=expected_files, require_production=False
            )
            _, after = failure._validate_preserved_results(
                paths, expected_files=expected_files, require_production=False
            )
            self.assertEqual(before, after)
            self.assertEqual(
                summary.evidence_semantic_sha256, evidence["semantic_sha256"]
            )

    def test_verifier_rejects_noncanonical_format_and_orphan(self) -> None:
        with TemporaryDirectory() as directory:
            paths, expected_files = _write_fixture(Path(directory))
            result, _ = failure._validate_preserved_results(
                paths, expected_files=expected_files, require_production=False
            )
            evidence = failure._build_failure_evidence(result)
            paths.failure_evidence.write_text(
                json.dumps(evidence, sort_keys=True), encoding="utf-8"
            )
            with self.assertRaisesRegex(
                failure.CrossBenchmarkDivergenceFailureError, "formatting"
            ):
                failure._verify_failure_evidence_at(
                    paths, expected_files=expected_files, require_production=False
                )
            paths.failure_evidence.write_bytes(failure._pretty_json_bytes(evidence))
            orphan = paths.failure_evidence.with_name(
                f".{paths.failure_evidence.name}.candidate"
            )
            orphan.write_bytes(b"partial")
            with self.assertRaisesRegex(
                failure.CrossBenchmarkDivergenceFailureError, "orphan"
            ):
                failure._verify_failure_evidence_at(
                    paths, expected_files=expected_files, require_production=False
                )

    def test_module_import_does_not_load_runner_or_numeric_stack(self) -> None:
        module_path = Path(failure.__file__).resolve()
        code = (
            "import importlib.util,json,sys;"
            f"p={str(module_path)!r};"
            "s=importlib.util.spec_from_file_location('failure_probe',p);"
            "m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;"
            "s.loader.exec_module(m);"
            "names=['numpy','torch','transformers',"
            "'agent_tool_reliability.evaluation.cross_benchmark_divergence_analysis'];"
            "print(json.dumps({k:(k in sys.modules) for k in names}))"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=failure.PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        loaded = json.loads(completed.stdout)
        self.assertTrue(all(not state for state in loaded.values()))


if __name__ == "__main__":
    unittest.main()
