# CountingEnv LangGraph workflow replay v1

이 보고서는 committed raw-free evidence를 결정적으로 렌더링한다. Threshold나 model을 다시 선택하지
않고, 기존 threshold `0.5` decision과 frozen action outcome을 LangGraph state transition으로 replay한
integration 결과다. 새 unbiased performance estimate 또는 live end-to-end agent 결과가 아니다.

```mermaid
flowchart TD
    S["START"] --> V["validate_input"]
    V --> R["route"]
    R -->|"probe=0 · 42"| D["direct_answer"]
    R -->|"probe=1 · 13"| T["tool_result"]
    T -->|"success · 13"| F["finalize"]
    T -->|"failure · 0"| A["fallback_abstain"]
    A --> F
    D --> F
    F --> E["END"]
```

## Aggregate

| assigned | success | failure | direct | tool | retries |
|---:|---:|---:|---:|---:|---:|
| 55 | 48 | 7 | 42 | 13 | 0 |

| outcome | count |
|---|---:|
| `direct-success` | 35 |
| `direct-failure` | 7 |
| `tool-success` | 13 |
| `tool-failure-abstain` | 0 |

## Difficulty

| difficulty | assigned | success | failure | direct | tool |
|---|---:|---:|---:|---:|---:|
| easy | 20 | 20 | 0 | 20 | 0 |
| medium | 20 | 18 | 2 | 17 | 3 |
| hard | 15 | 10 | 5 | 5 | 10 |

## Interpretation boundary

- `direct-failure=7`을 결과를 본 뒤 tool route로 바꾸지 않았다.
- Production tool route 13개는 모두 frozen pilot observation에서 success였으므로 fallback은 0회였다.
- Fallback path 자체는 사전등록 후 synthetic test에서 검증했다.
- Model generation, tool execution, threshold/model selection, official-test access는 이 replay에서 0회다.
- Tracked evidence에는 row ID, label, node trace, prompt/answer/tool result가 없다.

Source evidence SHA-256: `f45e3d771f9b4038ed8359e5cfe069be7f21c6a0b94478ee9503454ac963a4b1`
Source semantic SHA-256: `a43703098c1a3a761e7b45fc75ba74385a385713d2173087df1c3e6f182e3a9f`
