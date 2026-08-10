# Phase 2 decision baseline summary

## 목적

Qwen3-1.7B의 probe-free tool routing interface 두 가지를 behavioral label에 대해 평가하고,
frozen hidden-state linear probe와 동일 행에서 기술적으로 비교한다.

## 독립 baseline 결과

| Router | Evaluable | Accuracy | Balanced accuracy | Confusion TN/FP/FN/TP |
|---|---:|---:|---:|---:|
| Native tool choice | 157 | 0.5414012739 | 0.5068493151 | 1/72/0/84 |
| Explicit TOOL/DIRECT prompt | 111 | 0.6486486486 | 0.6331449468 | 25/22/17/47 |

두 행 집합은 다르므로 위 balanced accuracy를 직접 빼지 않는다.

## Same-row 3-way comparison

세 router가 모두 binary decision을 낸 common population은 **103행**이다.

| Router | Accuracy | Balanced accuracy | Confusion TN/FP/FN/TP |
|---|---:|---:|---:|
| Probe | 0.8543689320 | 0.8609422492 | 44/3/12/44 |
| Prompt | 0.6893203883 | 0.6766717325 | 25/22/10/46 |
| Native | 0.5533980583 | 0.5106382979 | 1/46/0/56 |

- Probe − prompt balanced accuracy: +0.1842705167
- Prompt − native balanced accuracy: +0.1660334347
- Probe − native balanced accuracy: +0.3503039514

## Coverage

- Native binary + prompt binary: 103
- Native binary + prompt null: 54
- Native null + prompt binary: 8
- Native null + prompt null: 2

Null은 0/1로 대체하지 않았다.

## 해석 한계

이 보고서는 development/model-selection validation의 decision-only 기술 통계다. Tool을 실제로 실행하지
않았고 task success, latency, token/cost 절감도 측정하지 않았다. 따라서 end-to-end agent baseline이나
unbiased final evaluation으로 해석하지 않는다.

Result semantic SHA-256: `fdab606bb8cc73d12c9eda44358f8496ea78c067ab05048d8de9e8ce7b114024`
