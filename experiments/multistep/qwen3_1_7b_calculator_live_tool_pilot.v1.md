# Qwen3-1.7B frozen-probe CalculatorEnv live tool pilot

이 보고서는 이미 관찰된 Phase 7 preflight 3개 task에 frozen route를 적용한 calculator-only bounded pilot이다.
새 model/probe inference나 final-answer generation은 수행하지 않았으며 unbiased confirmation이 아니다.

## Overall

| Metric | Result |
|---|---:|
| Assigned tasks | 3 |
| Task success | 0/3 (`0E-12`) |
| Completed steps | 2/9 (`0.222222222222`) |
| Tool execution accuracy | 2/2 (`1.000000000000`) |
| Terminal tool skips | 3 |

## Difficulty

| Difficulty | Task success | Completed / assigned steps | Terminal reason |
|---|---:|---:|---|
| easy | 0/1 | 0/3 | tool_skip |
| medium | 0/1 | 1/3 | tool_skip |
| hard | 0/1 | 1/3 | tool_skip |

## Boundaries

- Frozen Phase 7 probabilities were reused without fit, refit, threshold search, or inference.
- Arithmetic expressions were executed by an allowlisted AST evaluator; source step strings were verifier targets only.
- Direct route is a terminal tool skip and later steps are neither executed nor traced.
- This three-task result does not establish generalization, causal improvement, or production policy selection.
