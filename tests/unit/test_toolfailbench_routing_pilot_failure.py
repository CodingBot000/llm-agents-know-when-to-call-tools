from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from agent_tool_reliability.evaluation import toolfailbench_routing_pilot_failure as failure


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = PROJECT_ROOT / "scripts/record_toolfailbench_routing_pilot_failure.py"
MODULE_PATH = PROJECT_ROOT / (
    "src/agent_tool_reliability/evaluation/toolfailbench_routing_pilot_failure.py"
)


class ToolFailBenchRoutingPilotFailureTests(unittest.TestCase):
    def test_semantic_hash_is_canonical_and_raw_free(self) -> None:
        value = {"status": "failure", "nested": {"count": 40}}
        value["semantic_sha256"] = failure.semantic_sha256(value)
        self.assertEqual(value["semantic_sha256"], failure.semantic_sha256(value))
        failure._scan_raw_free(value)
        with self.assertRaisesRegex(
            failure.ToolFailBenchRoutingPilotFailureError, "forbidden"
        ):
            failure._scan_raw_free({"nested": {"task_ids": [1]}})

    def test_no_clobber_writer_is_idempotent_and_preserves_distinct_bytes(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            parent = root / "manifest"
            parent.mkdir()
            path = parent / "failure.json"
            payload = b"fixed\n"
            failure._write_no_clobber(path, payload, root=root)
            first = (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns)
            failure._write_no_clobber(path, payload, root=root)
            self.assertEqual(
                first, (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns)
            )
            path.write_bytes(b"competing\n")
            with self.assertRaisesRegex(
                failure.ToolFailBenchRoutingPilotFailureError, "distinct"
            ):
                failure._write_no_clobber(path, payload, root=root)
            self.assertEqual(path.read_bytes(), b"competing\n")

    def test_writer_rejects_symlink_leaf(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            parent = root / "manifest"
            parent.mkdir()
            target = root / "target"
            target.write_bytes(b"preserve")
            path = parent / "failure.json"
            path.symlink_to(target)
            with self.assertRaisesRegex(
                failure.ToolFailBenchRoutingPilotFailureError, "symlink"
            ):
                failure._write_no_clobber(path, b"fixed\n", root=root)
            self.assertEqual(target.read_bytes(), b"preserve")

    def test_module_is_stdlib_only_and_does_not_import_numeric_stack(self) -> None:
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
            [sys.executable, "-c", code],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(
            json.loads(completed.stdout),
            {"numpy": False, "torch": False, "transformers": False},
        )

    def test_cli_requires_offline_and_has_no_path_override(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "verify"],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("requires --offline", completed.stderr)
        redirected = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "verify", "--offline", "--path", "/tmp/x"],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(redirected.returncode, 2)
        self.assertIn("unrecognized arguments", redirected.stderr)


if __name__ == "__main__":
    unittest.main()
