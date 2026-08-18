#!/usr/bin/env python3
"""Run the repository's portable or artifact-aware verification boundary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PORTABLE_TEST_MODULES = (
    "tests.unit.test_package_layout",
    "tests.unit.test_label_protocol",
    "tests.unit.test_feature_protocol",
    "tests.unit.test_model_provenance",
    "tests.unit.test_probe_split",
    "tests.unit.test_qwen3_inputs",
    "tests.unit.test_qwen3_generation",
    "tests.unit.test_qwen3_hidden_states",
    "tests.unit.test_runtime",
    "tests.unit.test_unified_eval_harness",
    "tests.unit.test_resource_snapshot",
    "tests.unit.test_agent_trace_contract",
    "tests.unit.test_agent_trace",
    "tests.unit.test_agent_trace_adapter_contract",
    "tests.unit.test_agent_trace_adapter",
    "tests.unit.test_agent_trace_integration_smoke_contract",
    "tests.unit.test_agent_trace_integration_smoke_contract_v2",
    "tests.unit.test_calculator_live_multistep_contract",
    "tests.unit.test_oracle_final_answer_contract",
    "tests.unit.test_oracle_final_answer_diagnostic",
    "tests.unit.test_oracle_final_answer_contract_v2",
    "tests.unit.test_oracle_final_answer_diagnostic_v2",
    "tests.unit.test_docker_portability",
    "tests.unit.test_project_checks",
    "tests.unit.test_portfolio_documents",
    "tests.integration.test_unified_eval_harness_cli",
    "tests.integration.test_qwen3_label_generation",
    "tests.integration.test_qwen3_hidden_state_extraction",
    "tests.integration.test_qwen3_probe_materialization",
    "tests.integration.test_observe_resources_cli",
    "tests.integration.test_agent_trace_contract_cli",
    "tests.integration.test_agent_trace_cli",
    "tests.integration.test_agent_trace_adapter_contract_cli",
    "tests.integration.test_agent_trace_adapter",
    "tests.integration.test_agent_trace_integration_smoke_contract_cli",
    "tests.integration.test_agent_trace_integration_smoke_contract_v2_cli",
    "tests.integration.test_calculator_live_multistep_contract_cli",
    "tests.integration.test_oracle_final_answer_contract_cli",
    "tests.integration.test_oracle_final_answer_diagnostic_cli",
    "tests.integration.test_oracle_final_answer_contract_v2_cli",
    "tests.integration.test_project_check_cli",
)


def commands_for(scope: str) -> tuple[tuple[str, ...], ...]:
    if scope == "portable":
        return (
            (sys.executable, "-m", "compileall", "-q", "src", "scripts", "tests"),
            (sys.executable, "-m", "unittest", "-v", *PORTABLE_TEST_MODULES),
        )
    if scope == "full":
        return (
            (sys.executable, "-m", "compileall", "-q", "src", "scripts", "tests"),
            (
                sys.executable, "-m", "unittest", "discover", "-s", "tests/unit",
                "-p", "test_*.py",
            ),
            (
                sys.executable, "-m", "unittest", "discover", "-s", "tests/integration",
                "-p", "test_*.py",
            ),
            ("git", "diff", "--check"),
        )
    raise ValueError(f"unsupported check scope: {scope}")


def run_checks(scope: str) -> dict[str, object]:
    commands = commands_for(scope)
    for command in commands:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    return {
        "action": "checked",
        "scope": scope,
        "command_count": len(commands),
        "portable_test_module_count": len(PORTABLE_TEST_MODULES) if scope == "portable" else None,
        "local_artifact_dependent_tests_included": scope == "full",
        "status": "success",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("portable", "full", "list"))
    parser.add_argument("--offline", action="store_true")
    arguments = parser.parse_args()
    if not arguments.offline:
        parser.error("every command requires --offline")
    if arguments.scope == "list":
        result = {
            "action": "listed",
            "portable_test_modules": list(PORTABLE_TEST_MODULES),
            "full_requires_local_ignored_artifacts": True,
        }
    else:
        result = run_checks(arguments.scope)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
