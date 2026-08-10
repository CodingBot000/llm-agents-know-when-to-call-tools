# Phase 2 decision and bounded success summary

## 목적

Validation에서 측정한 세 router의 decision 품질과, 별도 CountingEnv 55행에서 frozen decision을 실제 shared
tool outcome에 연결한 bounded success pilot을 서로 다른 모집단·지표로 분리해 보고한다.

## Same-row decision comparison

세 router가 모두 binary decision을 낸 common population은 **103행**이다.

| Router | Accuracy | Balanced accuracy |
|---|---:|---:|
| Probe | 0.8543689320 | 0.8609422492 |
| Prompt | 0.6893203883 | 0.6766717325 |
| Native | 0.5533980583 | 0.5106382979 |

이 표는 behavioral label에 대한 decision 품질이며 tool을 실행한 결과가 아니다.

## CountingEnv bounded success pilot

Binary-valid 55행 모두에 같은 action generator와 executor를 적용했다. Tool action은 55/55 correct였다.

| Router | Assigned success | Rate | DIRECT | TOOL | Abstain |
|---|---:|---:|---:|---:|---:|
| Native | 55/55 | 1.0000000000 | 1 | 54 | 0 |
| Probe | 48/55 | 0.8727272727 | 42 | 13 | 0 |
| Prompt | 30/55 | 0.5454545455 | 14 | 20 | 21 |

- Probe − prompt success-rate difference: +0.3272727273
- Probe − native success-rate difference: -0.1272727273

## 해석 한계

CountingEnv의 계산 도구는 이 run에서 모두 정답이었고 tool 사용 비용을 차감하지 않았다. 따라서 거의 항상
TOOL인 native가 유리하다. 이 결과는 single-environment development validation pilot이며, 다른 environment,
multi-step agent, latency/cost-adjusted utility 또는 unbiased final evaluation을 증명하지 않는다.

이 v2는 이미 커밋된 aggregate를 연결했을 뿐 새 row join, model operation, tool execution 또는 metric 계산을
수행하지 않았다. 기존 `result.v1.json`과 `summary.md`는 decision-only 역사 기록으로 보존한다.

Result semantic SHA-256: `f2ffb2d5438b95cf96e1910785925a3e51b5a979d15b2c535fcf534519295165`
