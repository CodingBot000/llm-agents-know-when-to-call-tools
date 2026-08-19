# Limitations and non-claims

## 1. Not an exact official reproduction

The paper's official runtime uses a different inference stack, precision, parallelism and multi-model grid. This project uses Qwen3-1.7B with a
local Apple MPS/FP16 protocol and independently written prompts, parsers and routing code.

The results should not be compared as if every official condition were matched.

## 2. Model and hardware scope

- One primary model size
- Apple Silicon MPS rather than CUDA/tensor parallel
- No six-model/three-seed Probe&Prefill generation grid
- No claim of cross-hardware activation-hash identity

## 3. Label dependence

Tool necessity is behavioral and model-specific. A task labeled tool-required for this model/protocol may not have the same label for another model,
prompt, parser or decoding configuration.

## 4. Multi-step scope

The large multi-step evaluation was teacher-forced. The bounded live pilot used only three prior-exposed CalculatorEnv tasks. CodeExecutor and
Retriever were not included in the live tool confirmation.

## 5. Final-answer scope

The Oracle-route final-answer diagnostic used the same three Calculator tasks. Its `0/3` strict result identifies a protocol-format failure in
that control; it does not estimate general final-answer reliability.

## 6. External benchmark scope

ToolFailBench and BFCL evaluations were primarily routing evaluations. A full ToolFailBench Result-Ignore/Output-Fabrication final-answer benchmark
was not executed.

## 7. Statistical scope

- No significance claim for cross-benchmark differences
- No pooled effect across incompatible populations
- No causal interpretation of layer or policy ablations
- No post-hoc policy winner selected from holdout results

## 8. Operational scope

- GitHub Actions workflow is configured, but hosted success was not observed during the recorded project lifecycle.
- Docker was verified locally on Linux/arm64 through Docker Desktop; multi-platform publication was not performed.
- No external telemetry backend was connected.

## 9. Public artifact scope

The public repository contains source, contracts and raw-free evidence. It does not contain every local artifact required for full numerical replay.
Portable verification is reproducible from a clean checkout; full historical replay requires separately acquired pinned assets.

## 10. Completion meaning

`complete-with-declared-limitations` means the planned portfolio objective and selected diagnostics are complete. It does not mean every optional
extension or official runtime configuration has been executed.
