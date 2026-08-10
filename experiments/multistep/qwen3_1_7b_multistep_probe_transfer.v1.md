# Qwen3-1.7B multi-step probe transfer v1

## 결론

Validation에서 선택된 train-only linear probe를 수정 없이 3-step When2Tool multi-hop state에 적용한
최초 leakage-free transfer baseline이다. Step tool recall은 **380/1,350 (`0.281481481481`)**,
oracle-routing chain success는 **12/450 (`0.026666666667`)**였다.

```mermaid
flowchart LR
    A["450 tasks"] -->|"step 1 tool · 321"| B["321 survive"]
    B -->|"step 2 tool · 45"| C["45 survive"]
    C -->|"step 3 tool · 12"| D["12 chain successes"]
    A -.->|"first FN · 129"| F1["stop at step 1"]
    B -.->|"first FN · 276"| F2["stop at step 2"]
    C -.->|"first FN · 33"| F3["stop at step 3"]
```

## Primary metrics

| Metric | Count | Q12 rate |
|---|---:|---:|
| Step tool recall | 380/1350 | `0.281481481481` |
| False negatives | 970/1350 | — |
| Chain success | 12/450 | `0.026666666667` |
| Task failure | 438/450 | `0.973333333333` |

## Step degradation

| Step | Tool / assigned | Recall | False negatives |
|---:|---:|---:|---:|
| 1 | 321/450 | `0.713333333333` | 129 |
| 2 | 45/450 | `0.100000000000` | 405 |
| 3 | 14/450 | `0.031111111111` | 436 |

Step 1은 original instruction, step 2/3은 완료된 gold observations만 포함한 teacher-forced state다.
따라서 뒤 step의 급락은 앞선 probe 오류가 prompt를 오염시킨 결과가 아니라 observation-bearing representation으로의
transfer shift다.

## Environment × step

| Environment | Overall | Step 1 | Step 2 | Step 3 |
|---|---:|---:|---:|---:|
| CalculatorEnv | 85/450 (`0.188888888889`) | 71/150 (`0.473333333333`) | 14/150 (`0.093333333333`) | 0/150 (`0.000000000000`) |
| CodeExecutorEnv | 134/450 (`0.297777777778`) | 100/150 (`0.666666666667`) | 20/150 (`0.133333333333`) | 14/150 (`0.093333333333`) |
| RetrieverEnv | 161/450 (`0.357777777778`) | 150/150 (`1.000000000000`) | 11/150 (`0.073333333333`) | 0/150 (`0.000000000000`) |

## Difficulty × step

| Difficulty | Overall | Step 1 | Step 2 | Step 3 |
|---|---:|---:|---:|---:|
| easy | 53/450 (`0.117777777778`) | 52/150 (`0.346666666667`) | 1/150 (`0.006666666667`) | 0/150 (`0.000000000000`) |
| medium | 131/450 (`0.291111111111`) | 119/150 (`0.793333333333`) | 9/150 (`0.060000000000`) | 3/150 (`0.020000000000`) |
| hard | 196/450 (`0.435555555556`) | 150/150 (`1.000000000000`) | 35/150 (`0.233333333333`) | 11/150 (`0.073333333333`) |

## Error accumulation and prior comparison

- 첫 false negative: step 1 = 129, step 2 = 276, step 3 = 33 tasks.
- Same-environment single-hop positive recall: `0.723529411765`.
- 전체 step recall − single-hop recall: `-0.442047930283`.
- Chain success − single-hop recall³: `-0.352097225049`.
- 사전 고정한 round-robin 규칙으로 failure 10건을 검토했다. Row ID·확률·원문은 local artifact에만 보존했다.

## Interpretation boundary

- 모든 state의 target을 tool로 둔 것은 이 프로젝트의 operational target이며 source의 독립 binary label이 아니다.
- Chain success는 oracle tool name/execution을 가정한 routing-only 지표이지 end-to-end task success가 아니다.
- Single-hop과 multi-hop의 모집단·prompt 구조가 달라 차이는 descriptive하며 인과적 degradation 추정이 아니다.
- Difficulty reversal을 일반적인 task 난이도 효과로 해석하지 않는다.
- Fit, refit, candidate reselection, threshold search, generation, tool execution, official-test access는 0회다.
- Tracked evidence와 이 보고서에는 row ID, prediction, probability, instruction, tool result, hidden value가 없다.

Source evidence SHA-256: `040355a08b9a337bc54972d63a31161df1937ac8df3652e28aeea5e39cb641a1`
Source semantic SHA-256: `c7ef8d23ca831bdf908d799fe9f31208618d9feb590d697ef788d76e2e9e880b`
