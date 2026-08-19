# Reproducibility guide

## 1. Reproducibility levels

The repository supports two distinct levels.

### Portable verification

Uses only committed source and raw-free evidence. It does not need ignored model outputs, raw rows or hidden tensors.

```bash
uv sync --locked
uv run --locked --offline python scripts/check.py portable --offline
```

At project closeout this boundary contained 41 explicit modules and 265 tests.

### Full local verification

Requires the ignored local artifacts produced by the numerical runs.

```bash
uv run --locked --offline python scripts/check.py full --offline
```

A fresh public clone does not contain these local artifacts, so the full command is not expected to reproduce every historical numerical output
without first acquiring the pinned source/model and rerunning the preregistered stages.

## 2. Catalog verification

```bash
uv run --locked --offline python scripts/evaluate.py verify --offline
uv run --locked --offline python scripts/evaluate.py list --offline
uv run --locked --offline python scripts/evaluate_v2.py verify --offline
uv run --locked --offline python scripts/evaluate_v2.py list --offline
```

Catalog v1 is immutable. Catalog v2 verifies the full v1 predecessor and adds the BFCL confirmation entry.

## 3. Docker verification

The pinned image reproduces the portable Linux CPU boundary rather than MPS/GPU production experiments.

```bash
docker build \
  --build-arg SOURCE_REVISION="$(git rev-parse HEAD)" \
  --tag agent-research-portable:local \
  .

docker run --rm --network none agent-research-portable:local
```

The verified historical image was built from an earlier clean source commit. Current source contains additional portable tests, so its image
digest is not expected to match that historical image.

## 4. Fixed execution pattern

Numerical stages generally expose four command classes:

```text
verify-input   metadata and source hashes only
run/evaluate   confirmation-gated defining operation
verify         structural, non-overwriting verification
strict-replay  recompute allowed values without fit/reselection
```

Exact command names vary by stage. See each script's `--help` and the associated contract under `configs/`.

## 5. Environment isolation

| Environment | Purpose |
|---|---|
| Root | Qwen/Transformers materialization and portable checks |
| `environments/probe` | Preserved first probe runtime |
| `environments/probe_v2` | NumPy-only probe correction |
| `environments/workflow` | LangGraph orchestration |
| `environments/live_multistep` | LangGraph plus Parquet/Safetensors live pilot |

Do not merge these locks. They preserve the dependency state of historical results.

## 6. Source and model acquisition

- Dataset and model revisions are pinned in tracked manifests/configs.
- Downloaded rows, weights and tensors are intentionally not committed.
- Network access belongs only to explicit acquisition stages.
- Numerical evaluation and verification run offline after acquisition.

## 7. Verification expectations

A valid reproduction should report:

- Git commit and tree
- Contract and source hashes
- Model/dataset revision
- Runtime/device/dtype
- Population and denominator
- Null/skip handling
- Marker/result/evidence state
- Structural verification and replay outcome

Do not report only a final accuracy value.
