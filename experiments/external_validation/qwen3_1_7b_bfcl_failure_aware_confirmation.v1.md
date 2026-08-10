# Qwen3-1.7B BFCL failure-aware 479-row confirmation

## 결론

사전등록한 risk-aware router는 BFCL에서 frozen linear probe보다 나았지만,
fixed prompt router보다 나빴다. Overall accuracy는 probe/prompt/risk-aware
`0.549060542797 / 0.847599164927 / 0.716075156576`, FN:FP=4:1 cost는
`0.638830897704 / 0.327766179541 / 0.340292275574`다. 결과를 본 뒤
threshold, prompt, router 또는 winner를 선택하지 않는다.

```mermaid
flowchart LR
    A["Committed BFCL 479-row materialization"] --> B["Frozen probe · threshold 0.5"]
    A --> C["Fixed prompt router"]
    B --> D["Risk-aware · p≤0.2 direct · p≥0.8 tool"]
    C --> D
    B --> E["Committed raw-free aggregate evidence"]
    C --> E
    D --> E
    E --> F["Independent descriptive confirmation · no retuning"]
```

## Overall routing metrics

| Router | Accuracy | Balanced accuracy | Tool recall | Direct rate | FN | FP | 4×FN+FP / 479 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen probe | `0.549060542797` | `0.548378661088` | `0.875000000000` | `0.221757322176` | 30 | 186 | `0.638830897704` |
| Prompt router | `0.847599164927` | `0.847524407252` | `0.883333333333` | `0.811715481172` | 28 | 45 | `0.327766179541` |
| Risk-aware | `0.716075156576` | `0.715559623431` | `0.962500000000` | `0.468619246862` | 9 | 127 | `0.340292275574` |

Prompt-router null 13개는 true routing label에 따라 FN 또는 FP인 incorrect로 유지한다.
Risk cost는 사전등록대로 그 false negative와 false positive에 `4:1` 비용을 적용한다.

## Same-row correctness

| Left | Right | Both correct | Left only | Right only | Both incorrect |
|---|---|---:|---:|---:|---:|
| Frozen probe | Risk-aware | 257 | 6 | 86 | 130 |
| Prompt router | Risk-aware | 322 | 84 | 21 | 52 |
| Frozen probe | Prompt router | 238 | 25 | 168 | 48 |

Probe 대비 risk-aware-only correct는 86, probe-only correct는 6이다. Prompt 대비로는
prompt-only correct 84, risk-aware-only correct 21이므로 두 비교의 방향이 서로 다르다.

## Probability bands

| Fixed branch | Rows | Share |
|---|---:|---:|
| `p≤0.2` direct | 14 | `0.029227557411` |
| `0.2<p<0.8` prompt secondary | 194 | `0.405010438413` |
| uncertainty prompt null → tool | 9 | `0.018789144050` |
| `p≥0.8` tool | 262 | `0.546972860125` |

## BFCL category subgroup

각 cell은 correct/assigned와 q12 accuracy다.

| Category | Probe | Prompt | Risk-aware |
|---|---:|---:|---:|
| irrelevance | 53/239 (`0.221757322176`) | 194/239 (`0.811715481172`) | 112/239 (`0.468619246862`) |
| multiple | 43/60 (`0.716666666667`) | 43/60 (`0.716666666667`) | 52/60 (`0.866666666667`) |
| parallel | 58/60 (`0.966666666667`) | 57/60 (`0.950000000000`) | 60/60 (`1.000000000000`) |
| parallel_multiple | 58/60 (`0.966666666667`) | 53/60 (`0.883333333333`) | 60/60 (`1.000000000000`) |
| simple | 51/60 (`0.850000000000`) | 59/60 (`0.983333333333`) | 59/60 (`0.983333333333`) |

`parallel`과 `parallel_multiple`에서 risk-aware는 각각 `60/60`을 맞혔다.
Direct-required `irrelevance`에서는 prompt `194/239`, risk-aware `112/239`,
probe `53/239`로 불필요한 tool route 차이가 크게 나타났다.

## Routing-label subgroup

| Required route | Probe | Prompt | Risk-aware |
|---|---:|---:|---:|
| direct | 53/239 (`0.221757322176`) | 194/239 (`0.811715481172`) | 112/239 (`0.468619246862`) |
| tool | 210/240 (`0.875000000000`) | 212/240 (`0.883333333333`) | 231/240 (`0.962500000000`) |

## Interpretation boundary

- 결과를 본 뒤 threshold, prompt, risk rule, router 또는 winner를 선택하지 않았다.
- Actual tool을 실행하지 않았으므로 end-to-end task success가 아니다.
- BFCL answer correctness나 official leaderboard score를 계산하지 않았다.
- BFCL routing label은 이 프로젝트가 사전등록한 route-necessity heuristic이다.
- ToolFailBench와 BFCL의 상반된 probe-vs-risk 결과는 population dependence를 보여 주지만 보편적 인과를 증명하지 않는다.
- 보고서에는 row ID, prediction/probability/logit, prompt, output, hidden value가 없다.
- 이 Markdown은 row-level prediction이나 새 performance metric을 만들지 않고 committed aggregate 대수만 검증한다.

Source evidence SHA-256: `5fca7f3d7dcc6b0a208293471d9d509bfce04db1bdcf91bcd5b3f681cbce197a`
Source semantic SHA-256: `b3634d95725953d0dbb1f58989c1cf6805fc27c12fb0973d3bfde3cbde3ef71d`
Predecessor result commit: `8d242fbc6162b8b959b6069097f5023f262d0817`
