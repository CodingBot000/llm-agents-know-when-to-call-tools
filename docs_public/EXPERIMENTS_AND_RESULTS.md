# Experiments and results

## Reading the table

각 row는 population과 scientific role이 다르다. Validation, one-shot test, descriptive pilot와 post-hoc analysis를 하나의
leaderboard로 합치지 않는다.

## Main results

| Stage | Population | Role | Result | Boundary |
|---|---:|---|---|---|
| Linear-probe validation | 167 binary-valid | Model selection | AUROC `0.931069658992` | C 선택에 사용; unbiased 아님 |
| Independent official-test protocol | 1,959 binary-valid / 2,250 assigned | One-shot test | AUROC `0.918069930256`, accuracy `0.842266462481`, coverage `0.870666666667` | Exact official runtime reproduction 아님 |
| Three-router validation | 103 common rows | Paired descriptive | Balanced accuracy: probe `0.860942249240`, prompt `0.676671732523`, native `0.510638297872` | Same-row validation |
| Counting action pilot | 55 assigned | Bounded live action | Success: native `1.000`, probe `0.873`, prompt `0.545` | Calculator-like bounded tool |
| Threshold sweep | 55 × 11 thresholds | Descriptive trade-off | 모든 point 공개 | Winner 선택 없음 |
| Multi-step transfer | 1,350 states / 450 chains | External transfer | Step recall `0.281481481481`, chain `0.026666666667` | Teacher-forced states; end-to-end tool success 아님 |
| ToolFailBench pilot | 40 rows | Descriptive external pilot | Accuracy default/probe/prompt `0.650 / 0.875 / 0.725` | Routing-only |
| ToolFailBench holdout | 959 rows | One-shot external holdout | Probe `0.888425443170`; risk-aware `0.812304483837` | Fixed extension의 부정적 결과 |
| BFCL confirmation | 479 rows | Cross-benchmark confirmation | Accuracy probe/prompt/risk `0.549060542797 / 0.847599164927 / 0.716075156576` | Routing-only; no winner |
| Live Calculator | 3 tasks / 9 steps | Bounded live tool pilot | Task `0/3`, completed `2/9` (`0.222222222222`), tool correct `2/2` | N=3, prior-exposed calculator subset |
| Oracle final answer | Same 3 tasks | Downstream diagnostic | Exact `0/3`, format failure `3/3` | Oracle is diagnostic control, not policy |

## Key observations

### 1. Hidden-state signal was measurable

The frozen probe achieved strong one-shot AUROC under the independent local protocol. This supports decodability in the tested model and prompt
condition, not a universal claim about all models or tool interfaces.

### 2. Validation routing favored the probe

On the common 103-row validation denominator, the probe exceeded prompt and native routing in balanced accuracy. Because this is validation,
it is evidence for selection and diagnosis rather than an unbiased final estimate.

### 3. Multi-step transfer was weak

Single-hop representation quality did not translate into robust chain survival. Step recall fell to `0.281481481481`, and only 12 of 450
teacher-forced chains had all three tool predictions.

### 4. A plausible reliability extension became worse

The preregistered risk-aware policy let a prompt router override probe decisions in an uncertainty band. On ToolFailBench it lost more
probe-correct rows than it repaired, reducing accuracy and increasing the preregistered 4:1 risk cost.

### 5. Cross-benchmark direction was inconsistent

Risk-aware minus probe changed sign between ToolFailBench and BFCL. The project therefore reports population dependence rather than pooling the
two benchmarks into a new winner.

### 6. Actual tools did not remove routing failure

In the bounded Calculator pilot, both executed tool calls were correct, but every task terminated on a later direct route. This isolates route
survival from executor correctness.

### 7. Oracle routing did not fix final-answer formatting

With all three tool steps forced to complete, Qwen produced zero outputs matching the strict `<final>INTEGER</final>` protocol. All three were
classified as format failures. The prompt/parser was not changed after observing the result.

## Evidence entrypoints

- [Unified catalog v2](../experiments/evaluation/catalog.v2.md)
- [Multi-step report](../experiments/multistep/qwen3_1_7b_multistep_probe_transfer.v1.md)
- [ToolFailBench holdout](../experiments/external_validation/qwen3_1_7b_toolfailbench_risk_aware_holdout.v1.md)
- [BFCL confirmation](../experiments/external_validation/qwen3_1_7b_bfcl_failure_aware_confirmation.v1.md)
- [Live Calculator report](../experiments/multistep/qwen3_1_7b_calculator_live_tool_pilot.v1.md)
- [Oracle final-answer report](../experiments/multistep/qwen3_1_7b_oracle_final_answer_diagnostic.v2.md)

## What was not done

- No post-hoc threshold or prompt retuning on holdout results
- No cross-population pooled effect or significance claim
- No exact official multi-model generation grid
- No claim that Oracle routing is deployable
