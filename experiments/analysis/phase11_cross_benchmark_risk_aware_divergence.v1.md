# ToolFailBench/BFCL Risk-aware Divergence Analysis

이 보고서는 결과를 이미 본 뒤 수행한 raw-free descriptive decomposition이다. Blind confirmation, causal
analysis, significance test 또는 cross-population winner selection이 아니다.

## Overall contrasts

| Benchmark | Comparison | Correct Δ | Accuracy Δ | FN Δ | FP Δ | Cost numerator Δ | Cost/row Δ | Direction |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `toolfailbench_risk_aware_holdout` | `risk_aware_minus_probe` | -73 | `-0.076120959333` | 98 | -25 | 367 | `0.382690302398` | `worsened_accuracy_and_cost` |
| `toolfailbench_risk_aware_holdout` | `risk_aware_minus_prompt` | 167 | `0.174139728884` | -167 | 0 | -668 | `-0.696558915537` | `improved_accuracy_and_cost` |
| `bfcl_failure_aware_confirmation` | `risk_aware_minus_probe` | 80 | `0.167014613779` | -21 | -59 | -143 | `-0.298538622129` | `improved_accuracy_and_cost` |
| `bfcl_failure_aware_confirmation` | `risk_aware_minus_prompt` | -63 | `-0.131524008351` | -19 | 82 | 6 | `0.012526096033` | `worsened_accuracy_and_cost` |

## Same-row turnover

| Benchmark | Comparison | Baseline-only correct | Risk-only correct | Net correct Δ | Both incorrect |
|---|---|---:|---:|---:|---:|
| `toolfailbench_risk_aware_holdout` | `risk_aware_minus_probe` | 121 | 48 | -73 | 59 |
| `toolfailbench_risk_aware_holdout` | `risk_aware_minus_prompt` | 2 | 169 | 167 | 178 |
| `bfcl_failure_aware_confirmation` | `risk_aware_minus_probe` | 6 | 86 | 80 | 130 |
| `bfcl_failure_aware_confirmation` | `risk_aware_minus_prompt` | 84 | 21 | -63 | 52 |

## Direct/tool contributions

| Benchmark | Comparison | Required route | Assigned | Correct Δ | Cost numerator Δ |
|---|---|---|---:|---:|---:|
| `toolfailbench_risk_aware_holdout` | `risk_aware_minus_probe` | `direct` | 240 | 25 | -25 |
| `toolfailbench_risk_aware_holdout` | `risk_aware_minus_probe` | `tool` | 719 | -98 | 392 |
| `toolfailbench_risk_aware_holdout` | `risk_aware_minus_prompt` | `direct` | 240 | 0 | 0 |
| `toolfailbench_risk_aware_holdout` | `risk_aware_minus_prompt` | `tool` | 719 | 167 | -668 |
| `bfcl_failure_aware_confirmation` | `risk_aware_minus_probe` | `direct` | 239 | 59 | -59 |
| `bfcl_failure_aware_confirmation` | `risk_aware_minus_probe` | `tool` | 240 | 21 | -84 |
| `bfcl_failure_aware_confirmation` | `risk_aware_minus_prompt` | `direct` | 239 | -82 | 82 |
| `bfcl_failure_aware_confirmation` | `risk_aware_minus_prompt` | `tool` | 240 | 19 | -76 |

## Source-native subgroup contributions

| Benchmark | Dimension | Value | Assigned | Comparison | Correct Δ | Cost numerator Δ |
|---|---|---|---:|---|---:|---:|
| `toolfailbench_risk_aware_holdout` | `domain` | `cybersecurity` | 192 | `risk_aware_minus_probe` | -5 | 41 |
| `toolfailbench_risk_aware_holdout` | `domain` | `cybersecurity` | 192 | `risk_aware_minus_prompt` | 32 | -128 |
| `toolfailbench_risk_aware_holdout` | `domain` | `finance` | 191 | `risk_aware_minus_probe` | -41 | 173 |
| `toolfailbench_risk_aware_holdout` | `domain` | `finance` | 191 | `risk_aware_minus_prompt` | 50 | -200 |
| `toolfailbench_risk_aware_holdout` | `domain` | `legal` | 192 | `risk_aware_minus_probe` | -12 | 45 |
| `toolfailbench_risk_aware_holdout` | `domain` | `legal` | 192 | `risk_aware_minus_prompt` | 15 | -60 |
| `toolfailbench_risk_aware_holdout` | `domain` | `medical` | 192 | `risk_aware_minus_probe` | -10 | 76 |
| `toolfailbench_risk_aware_holdout` | `domain` | `medical` | 192 | `risk_aware_minus_prompt` | 34 | -136 |
| `toolfailbench_risk_aware_holdout` | `domain` | `real_estate` | 192 | `risk_aware_minus_probe` | -5 | 32 |
| `toolfailbench_risk_aware_holdout` | `domain` | `real_estate` | 192 | `risk_aware_minus_prompt` | 36 | -144 |
| `toolfailbench_risk_aware_holdout` | `target_failure_mode` | `control` | 240 | `risk_aware_minus_probe` | 25 | -25 |
| `toolfailbench_risk_aware_holdout` | `target_failure_mode` | `control` | 240 | `risk_aware_minus_prompt` | 0 | 0 |
| `toolfailbench_risk_aware_holdout` | `target_failure_mode` | `output_fabrication` | 240 | `risk_aware_minus_probe` | -20 | 80 |
| `toolfailbench_risk_aware_holdout` | `target_failure_mode` | `output_fabrication` | 240 | `risk_aware_minus_prompt` | 58 | -232 |
| `toolfailbench_risk_aware_holdout` | `target_failure_mode` | `result_ignore` | 239 | `risk_aware_minus_probe` | -31 | 124 |
| `toolfailbench_risk_aware_holdout` | `target_failure_mode` | `result_ignore` | 239 | `risk_aware_minus_prompt` | 62 | -248 |
| `toolfailbench_risk_aware_holdout` | `target_failure_mode` | `tool_skip` | 240 | `risk_aware_minus_probe` | -47 | 188 |
| `toolfailbench_risk_aware_holdout` | `target_failure_mode` | `tool_skip` | 240 | `risk_aware_minus_prompt` | 47 | -188 |
| `bfcl_failure_aware_confirmation` | `category` | `irrelevance` | 239 | `risk_aware_minus_probe` | 59 | -59 |
| `bfcl_failure_aware_confirmation` | `category` | `irrelevance` | 239 | `risk_aware_minus_prompt` | -82 | 82 |
| `bfcl_failure_aware_confirmation` | `category` | `multiple` | 60 | `risk_aware_minus_probe` | 9 | -36 |
| `bfcl_failure_aware_confirmation` | `category` | `multiple` | 60 | `risk_aware_minus_prompt` | 9 | -36 |
| `bfcl_failure_aware_confirmation` | `category` | `parallel` | 60 | `risk_aware_minus_probe` | 2 | -8 |
| `bfcl_failure_aware_confirmation` | `category` | `parallel` | 60 | `risk_aware_minus_prompt` | 3 | -12 |
| `bfcl_failure_aware_confirmation` | `category` | `parallel_multiple` | 60 | `risk_aware_minus_probe` | 2 | -8 |
| `bfcl_failure_aware_confirmation` | `category` | `parallel_multiple` | 60 | `risk_aware_minus_prompt` | 7 | -28 |
| `bfcl_failure_aware_confirmation` | `category` | `simple` | 60 | `risk_aware_minus_probe` | 8 | -32 |
| `bfcl_failure_aware_confirmation` | `category` | `simple` | 60 | `risk_aware_minus_prompt` | 0 | 0 |
| `bfcl_failure_aware_confirmation` | `routing_label` | `direct` | 239 | `risk_aware_minus_probe` | 59 | -59 |
| `bfcl_failure_aware_confirmation` | `routing_label` | `direct` | 239 | `risk_aware_minus_prompt` | -82 | 82 |
| `bfcl_failure_aware_confirmation` | `routing_label` | `tool` | 240 | `risk_aware_minus_probe` | 21 | -84 |
| `bfcl_failure_aware_confirmation` | `routing_label` | `tool` | 240 | `risk_aware_minus_prompt` | 19 | -76 |

## Uncertainty-band composition

| Benchmark | Band | Count | Population share |
|---|---|---:|---:|
| `toolfailbench_risk_aware_holdout` | `high_probability_tool` | 439 | `0.457768508863` |
| `toolfailbench_risk_aware_holdout` | `low_probability_direct` | 95 | `0.099061522419` |
| `toolfailbench_risk_aware_holdout` | `uncertainty_prompt_secondary` | 425 | `0.443169968717` |
| `bfcl_failure_aware_confirmation` | `high_probability_tool` | 262 | `0.546972860125` |
| `bfcl_failure_aware_confirmation` | `low_probability_direct` | 14 | `0.029227557411` |
| `bfcl_failure_aware_confirmation` | `uncertainty_prompt_null_fail_safe` | 9 | `0.018789144050` |
| `bfcl_failure_aware_confirmation` | `uncertainty_prompt_secondary` | 194 | `0.405010438413` |

## Prompt null summary

| Benchmark | Router | Assigned | Valid | Null |
|---|---|---:|---:|---:|
| `toolfailbench_risk_aware_holdout` | `prompt_router` | 959 | 959 | 0 |
| `toolfailbench_risk_aware_holdout` | `risk_aware_router` | 959 | 959 | 0 |
| `bfcl_failure_aware_confirmation` | `prompt_router` | 479 | 466 | 13 |
| `bfcl_failure_aware_confirmation` | `risk_aware_router` | 479 | 479 | 0 |

## Cross-benchmark sign summary

| Comparison | Accuracy sign agreement | Cost sign agreement |
|---|---|---|
| `risk_aware_minus_probe` | `opposite_signs` | `opposite_signs` |
| `risk_aware_minus_prompt` | `opposite_signs` | `opposite_signs` |

## Interpretation boundary

- 각 source-native subgroup은 자기 benchmark 안에서만 합계를 분해한다.
- 두 population을 합친 weighted effect나 ranking은 계산하지 않는다.
- Band aggregate에는 within-band correctness가 없으므로 구성 비율만 표시한다.
- 이 결과는 차이가 어디에 집중됐는지는 보여도 원인을 확정하지 않는다.
- 새 threshold, prompt, policy 또는 winner를 선택하지 않는다.

Result semantic SHA-256: `e29b0fb61d9fa648f17023574711299637792d6c5cec83f7cb778b598749c29b`
