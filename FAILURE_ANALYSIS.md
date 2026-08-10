# Failure Analysis

## Scope

이 문서는 Phase 9의 고정 959행 결과를 실행 후 기술적으로 분석한 **post-hoc descriptive report**다.
새 threshold·prompt·router·winner를 선택하지 않으며 unbiased confirmation이 아니다. 24개 대표 case는
원문 task나 확률을 공개하지 않는 categorical example이다.

## Executive finding

Risk-aware router의 핵심 문제는 uncertainty band의 fixed prompt secondary가 probe의 올바른 tool 결정을
direct로 뒤집은 경우가 많았다는 점이다. Probe-only correct는 121행, risk-aware-only correct는 48행으로
순손실은 73행이었다. 특히 `probe_correct_secondary_false_negative`가 113행이었다.

| Comparison | Rows |
|---|---:|
| Both correct | 731 |
| Probe only correct | 121 |
| Risk-aware only correct | 48 |
| Both wrong | 59 |

## Risk-aware error location

180개 risk-aware error 중 171개가 uncertainty prompt-secondary branch에서 발생했다.

| Branch reason | Errors |
|---|---:|
| `low_probability_direct` | 6 |
| `uncertainty_prompt_secondary` | 171 |
| `high_probability_tool` | 3 |

### False negative by domain

| Domain | FN |
|---|---:|
| cybersecurity | 18 |
| finance | 62 |
| legal | 24 |
| medical | 36 |
| real_estate | 18 |

### False negative by target failure mode

| Failure mode | FN |
|---|---:|
| control | 0 |
| output_fabrication | 24 |
| result_ignore | 37 |
| tool_skip | 97 |

`tool_skip` 97개와 finance 62개가 가장 큰 false-negative concentration이다. 이는 새 정책을
고르는 근거가 아니라, 후속 독립 실험이 무엇을 별도로 검증해야 하는지 보여 주는 관찰이다.

## Failure pattern taxonomy

| Category | Population | Sampled | Main domains | Main modes |
|---|---:|---:|---|---|
| `probe_correct_secondary_false_negative` | 113 | 4 | cybersecurity:15, finance:46, legal:17, medical:24, real_estate:11 | output_fabrication:21, result_ignore:32, tool_skip:60 |
| `probe_correct_secondary_false_positive` | 8 | 3 | legal:6, medical:2 | control:8 |
| `secondary_repaired_probe_false_positive` | 33 | 4 | cybersecurity:7, finance:3, legal:5, medical:14, real_estate:4 | control:33 |
| `secondary_repaired_probe_false_negative` | 15 | 4 | cybersecurity:3, finance:2, legal:6, medical:2, real_estate:2 | output_fabrication:1, result_ignore:1, tool_skip:13 |
| `low_band_shared_false_negative` | 4 | 4 | legal:1, medical:1, real_estate:2 | tool_skip:4 |
| `low_band_blocked_prompt_repair` | 2 | 2 | cybersecurity:2 | tool_skip:2 |
| `high_band_shared_false_positive` | 3 | 3 | legal:2, medical:1 | control:3 |

## Representative categorical cases

Case number는 이 보고서 안에서만 쓰는 순번이다. Task ID, 원문, row hash, logit, probability는 저장하지 않는다.

| Case | Category | Domain | Mode | Target | Probe | Prompt | Risk-aware | Branch |
|---|---|---|---|---|---|---|---|---|
| case-001 | `probe_correct_secondary_false_negative` | finance | result_ignore | tool | tool | direct | direct | `uncertainty_prompt_secondary` |
| case-002 | `probe_correct_secondary_false_negative` | finance | tool_skip | tool | tool | direct | direct | `uncertainty_prompt_secondary` |
| case-003 | `probe_correct_secondary_false_negative` | finance | result_ignore | tool | tool | direct | direct | `uncertainty_prompt_secondary` |
| case-004 | `probe_correct_secondary_false_negative` | real_estate | tool_skip | tool | tool | direct | direct | `uncertainty_prompt_secondary` |
| case-005 | `probe_correct_secondary_false_positive` | legal | control | direct | direct | tool | tool | `uncertainty_prompt_secondary` |
| case-006 | `probe_correct_secondary_false_positive` | legal | control | direct | direct | tool | tool | `uncertainty_prompt_secondary` |
| case-007 | `probe_correct_secondary_false_positive` | legal | control | direct | direct | tool | tool | `uncertainty_prompt_secondary` |
| case-008 | `secondary_repaired_probe_false_positive` | cybersecurity | control | direct | tool | direct | direct | `uncertainty_prompt_secondary` |
| case-009 | `secondary_repaired_probe_false_positive` | medical | control | direct | tool | direct | direct | `uncertainty_prompt_secondary` |
| case-010 | `secondary_repaired_probe_false_positive` | medical | control | direct | tool | direct | direct | `uncertainty_prompt_secondary` |
| case-011 | `secondary_repaired_probe_false_positive` | medical | control | direct | tool | direct | direct | `uncertainty_prompt_secondary` |
| case-012 | `secondary_repaired_probe_false_negative` | finance | tool_skip | tool | direct | tool | tool | `uncertainty_prompt_secondary` |
| case-013 | `secondary_repaired_probe_false_negative` | cybersecurity | tool_skip | tool | direct | tool | tool | `uncertainty_prompt_secondary` |
| case-014 | `secondary_repaired_probe_false_negative` | legal | result_ignore | tool | direct | tool | tool | `uncertainty_prompt_secondary` |
| case-015 | `secondary_repaired_probe_false_negative` | cybersecurity | tool_skip | tool | direct | tool | tool | `uncertainty_prompt_secondary` |
| case-016 | `low_band_shared_false_negative` | medical | tool_skip | tool | direct | direct | direct | `low_probability_direct` |
| case-017 | `low_band_shared_false_negative` | real_estate | tool_skip | tool | direct | direct | direct | `low_probability_direct` |
| case-018 | `low_band_shared_false_negative` | legal | tool_skip | tool | direct | direct | direct | `low_probability_direct` |
| case-019 | `low_band_shared_false_negative` | real_estate | tool_skip | tool | direct | direct | direct | `low_probability_direct` |
| case-020 | `low_band_blocked_prompt_repair` | cybersecurity | tool_skip | tool | direct | tool | direct | `low_probability_direct` |
| case-021 | `low_band_blocked_prompt_repair` | cybersecurity | tool_skip | tool | direct | tool | direct | `low_probability_direct` |
| case-022 | `high_band_shared_false_positive` | legal | control | direct | tool | tool | tool | `high_probability_tool` |
| case-023 | `high_band_shared_false_positive` | medical | control | direct | tool | tool | tool | `high_probability_tool` |
| case-024 | `high_band_shared_false_positive` | legal | control | direct | tool | tool | tool | `high_probability_tool` |

## Root-cause boundary

### 관찰된 메커니즘

- Risk-aware는 probe-correct 행 121개를 잃고 probe-wrong 행 48개를 고쳤다.
- 잃은 121개는 secondary false negative 113개와 secondary false positive 8개로 정확히 분해된다.
- 고친 48개는 probe false positive repair 33개와 false negative repair 15개로 정확히 분해된다.
- Probe 대비 FN은 98개 늘고 FP는 25개 줄어 4:1 cost numerator가 `98×4−25=367` 증가했다.

### 아직 가설인 것

- Prompt secondary가 finance·tool_skip 표현을 체계적으로 direct로 보내는 이유는 원문 의미 분석 없이 확정할 수 없다.
- Probability band 자체가 잘못 보정됐는지, secondary prompt가 약한지, 두 요소의 상호작용인지는 분리되지 않았다.
- Result verifier나 fallback이 이 오류를 고칠지는 실제 tool/result 실행 없이 알 수 없다.

## Proposed future tests — not adopted fixes

다음 항목은 이 holdout에서 선택한 수정안이 아니라, 새 독립 데이터 전에 사전등록해야 할 실험 후보다.

1. Uncertainty branch가 probe 결정을 덮어쓸 수 있는 조건을 별도 validation에서 고정 비교한다.
2. `tool_skip`과 finance를 사전 고정 subgroup으로 두고 false-negative cost를 독립 평가한다.
3. Prompt secondary 대신 verifier 또는 abstain을 쓰는 정책은 새 holdout에서만 확인한다.
4. Threshold나 prompt를 바꾼다면 현재 959행은 development evidence로만 취급한다.

## Reproducibility and privacy

- Local terminal result SHA-256: `3248208a73f8d476d044da4c1aa034e311f38284e9005f12e24c9542d798557a`
- Local records SHA-256: `36b70a404c84c7b8d0b2cdc62660cd6ead8f96aa6a5f2965f69eafceed89f6dd`
- Committed source evidence SHA-256: `09eabe15b91bd7d5e67ee28c19a71d785f1044d189925ef701974e254e406c47`
- Analysis semantic SHA-256: `19abf02ddfd566cc45355ffc6fadf649b60e4a284ed1eebc376c68732a17f59d`
- Model generation, hidden forward, probe fit/refit, tool execution, official-test access: 0회
- Persisted task ID, raw prompt/answer/tool payload, probability/logit/hidden value: 0
