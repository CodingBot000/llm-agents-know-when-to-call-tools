from __future__ import annotations

import importlib.util
import io
from pathlib import Path
from types import SimpleNamespace
import unittest
from contextlib import redirect_stderr, redirect_stdout


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/materialize_probe_official_test_v3.py"


def _load_cli() -> object:
    spec = importlib.util.spec_from_file_location("official_materialization_v3_cli", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Paths:
    @classmethod
    def production(cls, root: Path) -> object:
        return SimpleNamespace(root=root)


class OfficialMaterializationV3CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cli = _load_cli()

    def _system_exit(self, argv: list[str], loader: object) -> str:
        error = io.StringIO()
        with redirect_stderr(error), self.assertRaises(SystemExit):
            self.cli.main(argv, api_loader=loader)
        return error.getvalue()

    def test_offline_is_required_before_api_load(self) -> None:
        called = False

        def loader() -> object:
            nonlocal called
            called = True
            return object()

        message = self._system_exit(["verify-input"], loader)
        self.assertIn("requires --offline", message)
        self.assertFalse(called)

    def test_confirm_is_required_only_for_mutating_commands(self) -> None:
        loader = lambda: object()
        for command in self.cli.MUTATING_COMMANDS:
            message = self._system_exit([command, "--offline"], loader)
            self.assertIn("--confirm-materialization", message)
        message = self._system_exit(
            ["verify", "--offline", "--confirm-materialization"], loader
        )
        self.assertIn("required only", message)

    def test_verify_input_reports_no_numeric_operations(self) -> None:
        plan = SimpleNamespace(rows=(1, 2), shards=(1,), preflight_rows=(1,))
        execution = SimpleNamespace(files_sha256="a" * 64)
        state = {
            "candidates": {
                "preflight": False,
                "labels": False,
                "features": False,
                "readiness": False,
            },
            "evidence": {
                "preflight": False,
                "labels": False,
                "features": False,
                "readiness": False,
            },
        }
        api = SimpleNamespace(
            errors=(),
            Paths=_Paths,
            capture=lambda *_args, **_kwargs: execution,
            load=lambda _paths: ((1, 2), plan),
            inspect=lambda **_kwargs: state,
        )
        output = io.StringIO()
        with redirect_stdout(output):
            status = self.cli.main(["verify-input", "--offline"], api_loader=lambda: api)
        self.assertEqual(status, 0)
        payload = __import__("json").loads(output.getvalue())
        self.assertEqual(payload["action"], "verified-input")
        self.assertFalse(payload["model_or_tokenizer_loaded"])
        self.assertFalse(payload["id_domain_adapter_performed"])
        self.assertFalse(payload["label_materialization_performed"])
        self.assertFalse(payload["feature_materialization_performed"])
        self.assertFalse(payload["prediction_or_metric_computed"])

    def test_orphan_blocks_before_command_dispatch(self) -> None:
        plan = SimpleNamespace(rows=(1,), shards=(1,), preflight_rows=(1,))
        api = SimpleNamespace(
            errors=(),
            Paths=_Paths,
            capture=lambda *_args, **_kwargs: SimpleNamespace(files_sha256="a" * 64),
            load=lambda _paths: ((1,), plan),
            inspect=lambda **_kwargs: {
                "candidates": {"preflight": True},
                "evidence": {},
            },
        )
        message = self._system_exit(
            ["verify-input", "--offline"], lambda: api
        )
        self.assertIn("orphan candidate", message)


if __name__ == "__main__":
    unittest.main()
