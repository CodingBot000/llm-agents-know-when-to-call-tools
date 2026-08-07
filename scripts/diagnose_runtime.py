"""Print a JSON report for the Phase 1-A local runtime check."""

from __future__ import annotations

import json

from agent_tool_reliability.utils.runtime import (
    collect_runtime_diagnostics,
    run_tensor_smoke,
)


def main() -> int:
    diagnostics = collect_runtime_diagnostics()
    tensor_smoke = run_tensor_smoke(diagnostics.selection)
    report = diagnostics.to_dict()
    report["tensor_smoke"] = tensor_smoke.to_dict()
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if diagnostics.python_matches_target and tensor_smoke.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
