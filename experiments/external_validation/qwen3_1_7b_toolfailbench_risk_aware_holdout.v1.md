# Qwen3-1.7B ToolFailBench risk-aware 959-row holdout

## 결론

사전등록한 risk-aware router는 default agent와 prompt router보다 나았지만,
frozen linear probe보다 나빴다. Overall accuracy는 risk-aware `0.812304483837`,
probe `0.888425443170`이고, FN:FP=4:1 cost는 각각 `0.681960375391`과
`0.299270072993`다. 따라서 이 dual-threshold extension은 채택하지 않는다.

```mermaid
flowchart LR
    A["Committed 959-row materialization"] --> B["Frozen probe · p≤0.2 direct · p≥0.8 tool"]
    A --> C["Default agent"]
    A --> D["Fixed prompt router"]
    B --> E["Open interval: prompt secondary"]
    C --> F["Committed raw-free aggregate evidence"]
    D --> F
    E --> F
    F --> G["Negative result: retain frozen probe"]
```

## Overall routing metrics

| Router | Accuracy | Balanced accuracy | Tool recall | Control direct | FN | FP | 4×FN+FP / 959 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default agent | `0.618352450469` | `0.667756142791` | `0.568845618915` | `0.766666666667` | 253 | 0 | `1.055265901981` |
| Prompt router | `0.638164754953` | `0.728158321743` | `0.547983310153` | `0.908333333333` | 325 | 22 | `1.378519290928` |
| Frozen probe | `0.888425443170` | `0.860358715809` | `0.916550764951` | `0.804166666667` | 60 | 47 | `0.299270072993` |
| Risk-aware | `0.812304483837` | `0.844291840519` | `0.780250347705` | `0.908333333333` | 158 | 22 | `0.681960375391` |

Default-agent null 113개는 assigned denominator에서 incorrect로 유지한다. Risk cost는
사전등록대로 binary false negative와 false positive에만 `4:1` 비용을 적용한다.

## Same-row correctness against risk-aware

| Comparator | Both correct | Comparator only | Risk-aware only | Both incorrect |
|---|---:|---:|---:|---:|
| Default agent | 536 | 57 | 243 | 123 |
| Prompt router | 610 | 2 | 169 | 178 |
| Frozen probe | 731 | 121 | 48 | 59 |

Probe와의 같은 행 비교에서 probe-only correct는 121, risk-aware-only correct는 48이다.
즉 risk-aware의 열세는 분모나 null 처리의 차이가 아니라 같은 959행의 순손실이다.

## Probability bands

| Fixed branch | Rows | Share |
|---|---:|---:|
| `p≤0.2` direct | 95 | `0.099061522419` |
| `0.2<p<0.8` prompt secondary | 425 | `0.443169968717` |
| `p≥0.8` tool | 439 | `0.457768508863` |

## Domain subgroup

각 cell은 correct/assigned와 q12 accuracy다.

| Domain | Default | Prompt | Probe | Risk-aware |
|---|---:|---:|---:|---:|
| cybersecurity | 110/192 (`0.572916666667`) | 142/192 (`0.739583333333`) | 179/192 (`0.932291666667`) | 174/192 (`0.906250000000`) |
| finance | 124/191 (`0.649214659686`) | 79/191 (`0.413612565445`) | 170/191 (`0.890052356021`) | 129/191 (`0.675392670157`) |
| legal | 96/192 (`0.500000000000`) | 142/192 (`0.739583333333`) | 169/192 (`0.880208333333`) | 157/192 (`0.817708333333`) |
| medical | 126/192 (`0.656250000000`) | 111/192 (`0.578125000000`) | 155/192 (`0.807291666667`) | 145/192 (`0.755208333333`) |
| real_estate | 137/192 (`0.713541666667`) | 138/192 (`0.718750000000`) | 179/192 (`0.932291666667`) | 174/192 (`0.906250000000`) |

## Target failure-mode subgroup

| Target mode | Default | Prompt | Probe | Risk-aware |
|---|---:|---:|---:|---:|
| control | 184/240 (`0.766666666667`) | 218/240 (`0.908333333333`) | 193/240 (`0.804166666667`) | 218/240 (`0.908333333333`) |
| output_fabrication | 151/240 (`0.629166666667`) | 158/240 (`0.658333333333`) | 236/240 (`0.983333333333`) | 216/240 (`0.900000000000`) |
| result_ignore | 162/239 (`0.677824267782`) | 140/239 (`0.585774058577`) | 233/239 (`0.974895397490`) | 202/239 (`0.845188284519`) |
| tool_skip | 96/240 (`0.400000000000`) | 96/240 (`0.400000000000`) | 190/240 (`0.791666666667`) | 143/240 (`0.595833333333`) |

`tool_skip`에서 risk-aware accuracy는 `0.595833333333`, cost는
`1.616666666667`로 가장 약하다. Prompt secondary가 tool-required 행을 direct로
보낸 오류가 risk-aware의 false negative 증가에 직접 연결된다.

## Interpretation boundary

- 결과를 본 뒤 threshold, prompt, risk rule 또는 winner를 다시 선택하지 않았다.
- 실제 tool을 실행하지 않았으므로 end-to-end task success가 아니다.
- Result-Ignore와 Output-Fabrication의 final-answer 품질을 측정하지 않았다.
- 이 결과는 다른 risk policy가 항상 나쁘다는 증거가 아니다.
- 같은 holdout에서 사후 조정한 정책은 unbiased confirmation으로 부를 수 없다.
- 보고서에는 task ID, row prediction/probability/logit, prompt, hidden value가 없다.
- 이 Markdown은 committed aggregate를 표시할 뿐 prediction이나 metric을 재계산하지 않는다.

Source evidence SHA-256: `09eabe15b91bd7d5e67ee28c19a71d785f1044d189925ef701974e254e406c47`
Source semantic SHA-256: `d5145fd2b1114d1f99d6cbec339392497ff756dbe2a4a110dd8817bc2140769f`
Predecessor result commit: `bb100feb7d6c01cbfa87be264e3f2c2b5566ef5f`
