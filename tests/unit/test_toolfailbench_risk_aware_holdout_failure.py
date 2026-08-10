from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_tool_reliability.evaluation import (
    toolfailbench_risk_aware_holdout_failure as failure,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/record_toolfailbench_risk_aware_holdout_failure.py"
MODULE_PATH = PROJECT_ROOT / (
    "src/agent_tool_reliability/evaluation/"
    "toolfailbench_risk_aware_holdout_failure.py"
)


class ToolFailBenchRiskAwareHoldoutFailureTests(unittest.TestCase):
    def test_semantic_hash_and_raw_free_scanner(self) -> None:
        value = {"status": "failure", "nested": {"count": 48}}
        value["semantic_sha256"] = failure.semantic_sha256(value)
        self.assertEqual(value["semantic_sha256"], failure.semantic_sha256(value))
        failure._scan_raw_free(value)
        for key in ("records", "predictions", "hidden_states", "task_ids"):
            with self.subTest(key=key), self.assertRaisesRegex(
                failure.ToolFailBenchRiskAwareHoldoutFailureError, "forbidden"
            ):
                failure._scan_raw_free({"nested": {key: [1]}})

    def test_fixed_writer_rejects_arbitrary_path(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "failure.json"
            with self.assertRaisesRegex(
                failure.ToolFailBenchRiskAwareHoldoutFailureError, "fixed"
            ):
                failure._write_no_clobber(path, b"fixed\n", root=Path(directory))
            self.assertFalse(path.exists())

    def test_writer_is_idempotent_and_preserves_distinct_bytes(self) -> None:
        paths = failure.FailurePaths.production()
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            parent = root / "manifest"
            parent.mkdir()
            path = parent / "failure.json"
            synthetic = failure.FailurePaths(
                root=root,
                materialization_root=root / "materialization",
                candidate=root / "candidate",
                final=root / "final",
                shard_evidence=root / "shard-evidence",
                success_evidence=root / "success",
                evaluation_candidate=root / "evaluation-candidate",
                evaluation_final=root / "evaluation-final",
                evaluation_evidence=root / "evaluation-evidence",
                failure_evidence=path,
            )
            with patch.object(
                failure.FailurePaths, "production", return_value=synthetic
            ):
                failure._write_no_clobber(path, b"fixed\n", root=root)
                first = (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns)
                failure._write_no_clobber(path, b"fixed\n", root=root)
                self.assertEqual(
                    first, (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns)
                )
                path.write_bytes(b"competing\n")
                with self.assertRaisesRegex(
                    failure.ToolFailBenchRiskAwareHoldoutFailureError, "distinct"
                ):
                    failure._write_no_clobber(path, b"fixed\n", root=root)
                self.assertEqual(path.read_bytes(), b"competing\n")
        self.assertEqual(paths, failure.FailurePaths.production())

    def test_module_is_stdlib_only(self) -> None:
        source = MODULE_PATH.read_text(encoding="utf-8")
        for forbidden in ("import numpy", "import torch", "import transformers"):
            self.assertNotIn(forbidden, source)
        code = (
            "import importlib.util,json,sys;"
            f"p={str(MODULE_PATH)!r};"
            "s=importlib.util.spec_from_file_location('failure_probe',p);"
            "m=importlib.util.module_from_spec(s);sys.modules[s.name]=m;"
            "s.loader.exec_module(m);"
            "print(json.dumps({k:(k in sys.modules) for k in "
            "['numpy','torch','transformers']}))"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code], cwd=PROJECT_ROOT, check=False,
            capture_output=True, text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(
            json.loads(completed.stdout),
            {"numpy": False, "torch": False, "transformers": False},
        )

    def test_cli_requires_offline_and_has_no_path_override(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "verify"], cwd=PROJECT_ROOT,
            check=False, capture_output=True, text=True,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("requires --offline", completed.stderr)
        redirected = subprocess.run(
            [
                sys.executable, str(SCRIPT_PATH), "verify", "--offline",
                "--path", "/tmp/x",
            ],
            cwd=PROJECT_ROOT, check=False, capture_output=True, text=True,
        )
        self.assertEqual(redirected.returncode, 2)
        self.assertIn("unrecognized arguments", redirected.stderr)


if __name__ == "__main__":
    unittest.main()
