from __future__ import annotations

from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest import mock


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = PROJECT_ROOT / "scripts/run_official_test_source_http_preflight.py"


def _load_cli() -> object:
    spec = importlib.util.spec_from_file_location("http_preflight_cli_test", SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load HTTP preflight CLI")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class OfficialTestSourceHttpPreflightCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cli = _load_cli()

    def _context(self) -> SimpleNamespace:
        return SimpleNamespace(
            contract_file_sha256="a" * 64,
            environment={
                "required_absent_before_import": [
                    "HF_HUB_ENABLE_HF_TRANSFER",
                    "HF_HUB_OFFLINE",
                    "HF_XET_HIGH_PERFORMANCE",
                ],
                "required_before_import": {"HF_HUB_DISABLE_XET": "1"},
            },
            execution={"fixed": True},
        )

    def _fake_core(self, *, command: str) -> SimpleNamespace:
        report = SimpleNamespace(
            file_sha256="b" * 64,
            semantic_sha256="c" * 64,
            size_bytes=4_000,
            outcome_kind="http-preflight-passed",
        )
        evidence = SimpleNamespace(
            file_sha256="d" * 64,
            semantic_sha256="e" * 64,
            size_bytes=4_300,
            report=report,
        )
        transaction = SimpleNamespace(
            action="skip",
            evidence=evidence,
            network_operation_entered=False,
            preflight_executed=False,
            report=report,
        )
        calls: list[str] = []

        class Paths:
            @classmethod
            def production(cls, _root: Path) -> object:
                calls.append("paths")
                return object()

        core = SimpleNamespace(
            SourceHttpPreflightError=RuntimeError,
            HttpPreflightPaths=Paths,
            verify_production_http_preflight_context=lambda _root: (
                calls.append("context") or self._context()
            ),
            inspect_http_preflight_state=lambda **_kwargs: (
                calls.append("inspect")
                or SimpleNamespace(action="start", reason="absent")
            ),
            run_production_http_preflight_transaction=lambda *_args, **_kwargs: (
                calls.append("run") or transaction
            ),
            verify_production_http_preflight_artifacts=lambda *_args, **_kwargs: (
                calls.append("verify") or evidence
            ),
            calls=calls,
            intended_command=command,
        )
        return core

    def _invoke(self, argv: list[str], core: SimpleNamespace) -> dict[str, object]:
        output = io.StringIO()
        loaded_hub_modules = {
            name: sys.modules.pop(name)
            for name in tuple(sys.modules)
            if name == "huggingface_hub" or name.startswith("huggingface_hub.")
        }
        try:
            with (
                mock.patch.dict(
                    os.environ, {"HF_HUB_DISABLE_XET": "1"}, clear=True
                ),
                mock.patch.object(self.cli, "_load_core", return_value=core),
                redirect_stdout(output),
            ):
                code = self.cli.main(argv)
        finally:
            sys.modules.update(loaded_hub_modules)
        self.assertEqual(code, 0)
        return json.loads(output.getvalue())

    def test_exact_three_command_surface_and_no_path_override(self) -> None:
        parser = self.cli.build_parser()
        action = next(
            item for item in parser._actions if item.dest == "command"
        )
        self.assertEqual(tuple(action.choices), ("verify-input", "run", "verify"))
        with self.assertRaises(SystemExit):
            parser.parse_args(["verify", "--offline", "--path", "/tmp/x"])

    def test_offline_and_confirmation_gates_precede_core_load(self) -> None:
        cases = (
            ["verify-input"],
            ["verify"],
            ["run"],
            ["run", "--offline", "--confirm-preflight"],
            ["verify", "--offline", "--confirm-preflight"],
        )
        for argv in cases:
            with self.subTest(argv=argv), mock.patch.object(
                self.cli, "_load_core"
            ) as loader, self.assertRaises(SystemExit):
                self.cli.main(argv)
            loader.assert_not_called()

    def test_environment_gate_precedes_core_load(self) -> None:
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            mock.patch.object(self.cli, "_load_core") as loader,
            self.assertRaises(SystemExit),
        ):
            self.cli.main(["verify-input", "--offline"])
        loader.assert_not_called()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "HF_HUB_DISABLE_XET": "1",
                    "HF_HUB_OFFLINE": "1",
                },
                clear=True,
            ),
            mock.patch.object(self.cli, "_load_core") as loader,
            self.assertRaises(SystemExit),
        ):
            self.cli.main(["verify-input", "--offline"])
        loader.assert_not_called()

    def test_verify_input_dispatch_is_nonnumeric_and_network_free(self) -> None:
        core = self._fake_core(command="verify-input")
        summary = self._invoke(["verify-input", "--offline"], core)
        self.assertEqual(core.calls, ["context", "paths", "inspect"])
        self.assertEqual(summary["action"], "verified-input")
        self.assertEqual(summary["resume_action"], "start")
        self.assertFalse(summary["network_operation_entered"])
        self.assertFalse(summary["preflight_executed"])
        self.assertFalse(summary["official_test_row_values_read"])

    def test_run_skip_summary_does_not_claim_network_or_preflight(self) -> None:
        core = self._fake_core(command="run")
        summary = self._invoke(["run", "--confirm-preflight"], core)
        self.assertEqual(core.calls, ["context", "paths", "run"])
        self.assertEqual(summary["action"], "skip")
        self.assertFalse(summary["network_operation_entered"])
        self.assertFalse(summary["preflight_executed"])
        self.assertEqual(summary["outcome_kind"], "http-preflight-passed")

    def test_verify_dispatch_is_read_only(self) -> None:
        core = self._fake_core(command="verify")
        summary = self._invoke(["verify", "--offline"], core)
        self.assertEqual(core.calls, ["context", "paths", "verify"])
        self.assertEqual(summary["action"], "verified-terminal-artifacts")
        self.assertFalse(summary["network_operation_entered"])
        self.assertFalse(summary["preflight_executed"])

    def test_fresh_cli_import_loads_no_core_hub_or_parquet_package(self) -> None:
        source = (
            "import importlib.util,sys; "
            f"p={str(SCRIPT)!r}; "
            "s=importlib.util.spec_from_file_location('fresh_http_cli',p); "
            "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
            "bad=[x for x in sys.modules if x.startswith('agent_tool_reliability') "
            "or x=='huggingface_hub' or x.startswith('huggingface_hub.') "
            "or x in {'pyarrow','pandas'}]; print(bad)"
        )
        result = subprocess.run(
            [sys.executable, "-c", source],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()
