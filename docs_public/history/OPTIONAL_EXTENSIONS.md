# Optional extensions

These stages were performed after core results existed. They deepen the analysis but are not retroactively treated as Main completion criteria.

## 1. BFCL independent confirmation

### Motivation

The ToolFailBench risk-aware result was negative. A second benchmark was needed to determine whether the same direction appeared elsewhere.

### Design

- Pinned BFCL source revision before row access.
- Selected 479 rows through a content-blind population rule.
- Reused the frozen probe, prompt and risk-aware policy without retuning.
- Kept the evaluation routing-only.

### Result

Risk-aware improved over the probe on BFCL, while the fixed prompt router remained stronger. This contradicted the ToolFailBench direction and
motivated a population-dependence conclusion rather than a new winner.

## 2. Cross-benchmark divergence analysis

### Motivation

Describe where risk-aware minus probe differed between ToolFailBench and BFCL without pooling incompatible populations.

### Scope

- Same-row turnover
- Direct/tool contributions
- Benchmark-native subgroups
- Uncertainty-band composition

### Boundary

Post-hoc descriptive analysis only. No causal effect, significance test, pooled effect or policy selection.

## 3. Layer ablation

### Motivation

Check whether one middle or final layer could explain the all-layer probe result.

### Design

- Reused existing hidden tensors.
- Compared tuple indices 14 and 28.
- Fit train-only single-layer probes at the already fixed regularization value.
- Used validation only; official test was not reopened.

### Result

Both single layers had lower validation AUROC and worse log loss than the all-layer reference. The result did not select a new representation.

## 4. Trace adapter and workflow integration

### Motivation

Move from a trace schema to an actual workflow-event integration while retaining module independence and privacy.

### Work

- Event-to-trace adapter contract
- Standard-library deterministic adapter
- Synthetic direct/tool/abstain integration
- LangGraph workflow-to-private-store proof
- Historical-source verification correction for Docker evidence

### Result

Three synthetic workflow paths produced private traces and passed structural verification plus strict replay. This was an engineering proof, not a
performance result.

## 5. Bounded live Calculator pilot

### Motivation

The large multi-step evaluation was teacher-forced. A small live tool pilot could reveal whether routing or execution caused chain failure.

### Result

- Assigned tasks: 3
- Task success: 0
- Completed steps: 2/9
- Actual tool outputs: 2/2 correct

The executor worked when called, but frozen direct decisions terminated all chains.

## 6. Why these remain Optional

They use additional benchmarks, post-main ablations or narrow diagnostic populations. Their conclusions enrich the portfolio but should not make the
core project appear unfinished or turn every possible follow-up into a mandatory stage.
