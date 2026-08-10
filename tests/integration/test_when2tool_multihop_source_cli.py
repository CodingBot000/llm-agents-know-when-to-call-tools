from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/materialize_when2tool_multihop_source.py"
SPEC = importlib.util.spec_from_file_location("materialize_multihop_cli", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
cli = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = cli
SPEC.loader.exec_module(cli)


class MultiHopSourceCliTests(unittest.TestCase):
    def test_read_only_commands_require_offline(self) -> None:
        for argv in (["verify-input"], ["verify"]):
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit) as caught:
                    cli.main(argv)
                self.assertEqual(caught.exception.code, 2)

    def test_index_requires_confirmation_and_rejects_offline(self) -> None:
        for argv in (["index"], ["index", "--offline", "--confirm-source-access"]):
            with self.subTest(argv=argv):
                with self.assertRaises(SystemExit) as caught:
                    cli.main(argv)
                self.assertEqual(caught.exception.code, 2)

    def test_confirmation_is_index_only(self) -> None:
        with self.assertRaises(SystemExit) as caught:
            cli.main(["verify", "--offline", "--confirm-source-access"])
        self.assertEqual(caught.exception.code, 2)

    def test_verify_input_is_network_and_row_free(self) -> None:
        context = mock.Mock()
        context.contract_file_sha256 = "a" * 64
        context.execution = {"execution_files_sha256": "b" * 64}
        context.policy = mock.Mock()
        decision = mock.Mock(action="start")
        with mock.patch.object(cli, "verify_production_context", return_value=context) as verify_context, mock.patch.object(
            cli, "inspect_state", return_value=decision
        ):
            self.assertEqual(cli.main(["verify-input", "--offline"]), 0)
        verify_context.assert_called_once_with(require_clean=True)

    def test_verify_is_structural_and_read_only(self) -> None:
        summary = mock.Mock(
            manifest_file_sha256="c" * 64,
            manifest_semantic_sha256="d" * 64,
            train_rows=180,
            test_rows=450,
        )
        with mock.patch.object(
            cli, "verify_production_artifacts", return_value=summary
        ) as verify_artifacts:
            self.assertEqual(cli.main(["verify", "--offline"]), 0)
        verify_artifacts.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
