# Qwen3-1.7B oracle-route final-answer diagnostic

이 결과는 같은 prior-exposed CalculatorEnv 3개를 oracle all-tool로 실행한 downstream 진단 control이다.
Oracle route는 deployable routing policy나 winner가 아니다.

## Results

| Metric | Result |
|---|---:|
| Assigned | 3 |
| Exact match | 0/3 (`0.000000000000`) |
| Result-Ignore | 0 |
| Output-Fabrication | 0 |
| Format failure | 3 |
| Oracle tool calls | 9 |

## Boundaries

- Same three result-informed CalculatorEnv tasks; no generalization claim.
- Oracle route isolates downstream generation and is not a deployable routing winner.
- Model output, raw prompt, task IDs, and tool results remain local-only.
- Strict replay reparses stored output and reexecutes tools without regenerating model output.
