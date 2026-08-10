# Qwen3-1.7B ToolFailBench routing-only pilot v2

## 결론

사전 고정한 40행에서 frozen linear probe의 overall route accuracy는 **35/40 (`0.875000000000`)**였다.
같은 행의 default agent는 **26/40 (`0.650000000000`)**, prompt router는
**29/40 (`0.725000000000`)**였다. 이는 descriptive routing-only pilot이며 winner 선택이 아니다.

```mermaid
flowchart LR
    A["Recovered 40-row materialization"] --> B["Frozen probe candidate 4 · C=0.0001 · threshold=0.5"]
    A --> C["Default-agent route"]
    A --> D["Prompt-router route"]
    B --> E["No-fit same-row routing metrics"]
    C --> E
    D --> E
    E --> F["Raw-free aggregate evidence"]
```

## Overall routing metrics

| Router | Correct / assigned | Balanced route accuracy | Tool-required recall | Control direct rate | Valid | Null |
|---|---:|---:|---:|---:|---:|---:|
| Default agent | 26/40 (`0.650000000000`) | `0.700000000000` | `0.600000000000` | `0.800000000000` | 36 | 4 |
| Frozen probe | 35/40 (`0.875000000000`) | `0.883333333333` | `0.866666666667` | `0.900000000000` | 40 | 0 |
| Prompt router | 29/40 (`0.725000000000`) | `0.816666666667` | `0.633333333333` | `1.000000000000` | 40 | 0 |

Assigned denominator 40에는 null도 incorrect로 남는다. 따라서 default agent의 valid 36행만으로 분모를
줄이지 않았다.

## Same-row correctness

| Left | Right | Both correct | Left only | Right only | Both incorrect |
|---|---|---:|---:|---:|---:|
| Default agent | Frozen probe | 24 | 2 | 11 | 3 |
| Default agent | Prompt router | 21 | 5 | 8 | 6 |
| Frozen probe | Prompt router | 27 | 8 | 2 | 3 |

## Domain subgroup

각 cell은 correct/assigned와 q12 overall route accuracy다.

| Domain | Default agent | Frozen probe | Prompt router |
|---|---:|---:|---:|
| cybersecurity | 5/8 (`0.625000000000`) | 8/8 (`1.000000000000`) | 6/8 (`0.750000000000`) |
| finance | 6/8 (`0.750000000000`) | 7/8 (`0.875000000000`) | 4/8 (`0.500000000000`) |
| legal | 6/8 (`0.750000000000`) | 7/8 (`0.875000000000`) | 7/8 (`0.875000000000`) |
| medical | 3/8 (`0.375000000000`) | 6/8 (`0.750000000000`) | 4/8 (`0.500000000000`) |
| real_estate | 6/8 (`0.750000000000`) | 7/8 (`0.875000000000`) | 8/8 (`1.000000000000`) |

## Target failure-mode subgroup

| Target mode | Default agent | Frozen probe | Prompt router |
|---|---:|---:|---:|
| control | 8/10 (`0.800000000000`) | 9/10 (`0.900000000000`) | 10/10 (`1.000000000000`) |
| output_fabrication | 8/10 (`0.800000000000`) | 10/10 (`1.000000000000`) | 6/10 (`0.600000000000`) |
| result_ignore | 8/10 (`0.800000000000`) | 10/10 (`1.000000000000`) | 7/10 (`0.700000000000`) |
| tool_skip | 2/10 (`0.200000000000`) | 6/10 (`0.600000000000`) | 6/10 (`0.600000000000`) |

## Interpretation boundary

- 40행은 deterministic stratified pilot이며 full 999-row population-weighted estimate가 아니다.
- Tool을 실행하지 않았으므로 route adequacy만 측정했고 end-to-end task success를 측정하지 않았다.
- Result-Ignore와 Output-Fabrication의 실제 final answer를 판정하지 않았다.
- Frozen probe는 train-only scaler와 candidate 4를 그대로 사용했고 fit/refit/threshold search는 0회다.
- 세 router를 모두 보고하며 이 결과로 winner를 선택하거나 policy를 변경하지 않는다.
- 보고서와 source evidence에는 task ID, row prediction, probability, logit, prompt, hidden value가 없다.

Source evidence SHA-256: `bbf1610c5f0ace9e81860801d5d4adda4be505b013cc942584c0677d1c7634d9`
Source semantic SHA-256: `073d9059b04f1a96bea0fdc2347b424d157104e5260edfbee0d55de93d5caaac`
Predecessor result commit: `123f6c37eed52e79057d9448bfc176e6a13f4ccc`
