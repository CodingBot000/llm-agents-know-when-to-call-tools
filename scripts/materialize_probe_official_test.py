#!/usr/bin/env python3
"""Materialize the fixed When2Tool official-test source and probe inputs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "index-source",
            "preflight",
            "materialize-labels",
            "materialize-features",
            "readiness",
            "verify",
        ),
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--confirm-source-access", action="store_true")
    parser.add_argument("--confirm-materialization", action="store_true")
    return parser


def _report(command: str, details: dict[str, Any]) -> None:
    print(
        json.dumps(
            {
                "command": command,
                "status": "success",
                **details,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def main() -> int:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "index-source":
        if not args.confirm_source_access:
            parser.error("index-source requires --confirm-source-access")
        if args.offline:
            parser.error("index-source requires pinned online metadata verification")
        if args.confirm_materialization:
            parser.error("index-source forbids --confirm-materialization")
    else:
        if not args.offline:
            parser.error(f"{args.command} requires --offline")
        if args.confirm_source_access:
            parser.error(f"{args.command} forbids --confirm-source-access")
        if args.command in {
            "preflight",
            "materialize-labels",
            "materialize-features",
            "readiness",
        } and not args.confirm_materialization:
            parser.error(f"{args.command} requires --confirm-materialization")
        if args.command == "verify" and args.confirm_materialization:
            parser.error("verify forbids --confirm-materialization")
    try:
        from agent_tool_reliability.evaluation.probe_official_test import (
            OfficialTestPaths,
            ProbeOfficialTestError,
            assert_execution_context_current,
            capture_execution_context,
            inspect_state,
            load_source_index,
            require_committed_file,
            run_materialization_shard,
            run_preflight_transaction,
            run_production_feature_shard,
            run_production_label_shard,
            run_production_preflight,
            run_readiness_transaction,
            run_source_index_transaction,
            verify_completion_evidence,
            verify_preflight,
            verify_readiness,
            verify_source_manifest,
            write_completion_evidence,
        )
        paths = OfficialTestPaths.production()
        execution = capture_execution_context(require_clean=True)
        if args.command == "index-source":
            prior_manifest = paths.source_manifest.exists()
            prior_index = paths.source_index.exists()
            result = run_source_index_transaction(
                acquire=None,
                paths=paths,
                execution=execution,
                production=True,
            )
            _report(
                args.command,
                {
                    "action": (
                        "run-source-campaign"
                        if not prior_manifest and not prior_index
                        else (
                            "finalize-source-evidence"
                            if prior_index and not prior_manifest
                            else "verified-source-no-op"
                        )
                    ),
                    "official_source_campaign_performed": (
                        not prior_manifest and not prior_index
                    ),
                    "official_test_row_count": result["summary"]["row_count"],
                    "official_test_metric_evaluated": False,
                },
            )
            return 0

        state = inspect_state(paths)
        if state["orphan_candidates"]:
            raise ProbeOfficialTestError(
                f"orphan candidates require inspection: {state['orphan_candidates'][0]}"
            )
        if args.command == "verify" and not state["source_manifest"]:
            _report(
                args.command,
                {
                    "action": "verified-absent",
                    "next_command": "index-source",
                    "official_test_rows_accessed": False,
                    "official_test_metric_evaluated": False,
                    "state": state,
                },
            )
            return 0

        verify_source_manifest(paths)
        tasks, plan, _ = load_source_index(paths)
        tasks_by_id = {task.id: task for task in tasks}
        require_committed_file(paths.source_manifest, context=execution)

        if args.command == "preflight":
            result = run_preflight_transaction(
                paths=paths,
                tasks_by_id=tasks_by_id,
                plan=plan,
                execution=execution,
                operation=run_production_preflight,
                production=True,
            )
            _report(
                args.command,
                {
                    "action": "run-or-verify",
                    "infrastructure_pass": result["infrastructure_pass"],
                    "official_test_rows_accessed": True,
                    "official_test_metric_evaluated": False,
                    "preflight_row_count": 15,
                },
            )
            return 0

        if paths.evidence["preflight"].exists():
            verify_preflight(paths, plan)
            require_committed_file(paths.evidence["preflight"], context=execution)
        elif args.command != "verify":
            raise ProbeOfficialTestError(
                "committed successful preflight evidence is required"
            )

        if args.command in {"materialize-labels", "materialize-features"}:
            kind = "labels" if args.command == "materialize-labels" else "features"
            if kind == "features":
                verify_completion_evidence(stage="labels", paths=paths, plan=plan)
                require_committed_file(paths.evidence["labels"], context=execution)
            operation = (
                run_production_label_shard
                if kind == "labels"
                else run_production_feature_shard
            )
            ran = 0
            skipped = 0
            for shard in plan.shards:
                final = (
                    paths.labels_root if kind == "labels" else paths.features_root
                ) / "shards" / shard.shard_id
                existed = final.exists()
                assert_execution_context_current(execution, require_clean=True)
                run_materialization_shard(
                    kind=kind,
                    shard=shard,
                    tasks_by_id=tasks_by_id,
                    paths=paths,
                    execution=execution,
                    operation=operation,
                    production=True,
                )
                skipped += int(existed)
                ran += int(not existed)
            result = write_completion_evidence(
                stage=kind,
                paths=paths,
                execution=execution,
                plan=plan,
            )
            _report(
                args.command,
                {
                    "action": "run-or-resume",
                    "official_test_rows_accessed": True,
                    "official_test_metric_evaluated": False,
                    "ran_shards": ran,
                    "row_count": result["summary"]["row_count"],
                    "skipped_shards": skipped,
                },
            )
            return 0

        if args.command == "readiness":
            for stage in ("labels", "features"):
                verify_completion_evidence(stage=stage, paths=paths, plan=plan)
                require_committed_file(paths.evidence[stage], context=execution)
            result = run_readiness_transaction(
                paths=paths,
                plan=plan,
                execution=execution,
                production=True,
            )
            _report(
                args.command,
                {
                    "action": "run-or-verify",
                    "evaluation_allowed": result["gate"]["evaluation_allowed"],
                    "official_test_metric_evaluated": False,
                    "row_count": result["summary"]["assigned_count"],
                },
            )
            return 0

        # Structural verification follows the longest currently complete prefix.
        next_command = "preflight"
        if paths.evidence["preflight"].exists():
            next_command = "materialize-labels"
        if paths.evidence["labels"].exists():
            verify_completion_evidence(stage="labels", paths=paths, plan=plan)
            next_command = "materialize-features"
        if paths.evidence["features"].exists():
            verify_completion_evidence(stage="features", paths=paths, plan=plan)
            next_command = "readiness"
        if paths.evidence["readiness"].exists():
            verify_readiness(paths, plan)
            next_command = "evaluate"
        _report(
            args.command,
            {
                "action": "verified-current-prefix",
                "next_command": next_command,
                "official_test_metric_evaluated": False,
                "official_test_rows_accessed": True,
                "row_count": len(plan.rows),
                "state": inspect_state(paths),
            },
        )
        return 0
    except Exception as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
