# Unified Evaluation Catalog v2

이 catalog는 immutable v1의 9개 source에 BFCL failure-aware confirmation을 열 번째 source로 추가한다.
서로 다른 population과 scientific role을 같은 schema로 표시하지만 cross-population winner를 고르지 않는다.
Row-level prediction이나 새 performance metric은 만들지 않고 committed aggregate 대수만 검증한다.

```mermaid
flowchart LR
    A["Catalog v1 · 9 immutable results"] --> B["Exact hash + semantic verification"]
    C["BFCL committed confirmation"] --> B
    B --> D["Source-specific adapters"]
    D --> E["10 uniform experiment records"]
    E --> F["Catalog v2 JSON + Markdown"]
```

## Experiment inventory

| Phase | Experiment | Dataset | Scientific role | Independent | Claim boundary |
|---|---|---|---|---:|---|
| Phase 1-H | `linear_probe_model_selection_validation` | When2Tool single-hop validation | `model_selection_validation` | no | `used_for_candidate_selection_not_unbiased` |
| Phase 1-H | `linear_probe_official_test` | When2Tool official test | `one_shot_independent_test` | yes | `independent_local_protocol_not_official_code_reproduction` |
| Phase 2 | `three_router_common_validation` | When2Tool validation common rows | `paired_validation_comparison` | no | `validation_rows_and_availability_common_denominator` |
| Phase 2 | `counting_action_success_pilot` | When2Tool CountingEnv validation | `bounded_validation_pilot` | no | `bounded_counting_action_set_not_general_task_success` |
| Phase 5 | `counting_threshold_sweep` | When2Tool CountingEnv validation | `descriptive_validation_sweep` | no | `all_grid_points_reported_no_threshold_winner` |
| Phase 6 | `counting_langgraph_replay` | When2Tool CountingEnv validation | `deterministic_orchestration_replay` | no | `orchestration_replay_not_new_performance_estimate` |
| Phase 7 | `multistep_probe_transfer` | When2Tool multi-hop test | `external_transfer_evaluation` | yes | `teacher_forced_routing_chain_not_end_to_end_tool_success` |
| Phase 8 | `toolfailbench_routing_pilot` | ToolFailBench deterministic pilot | `descriptive_external_pilot` | no | `routing_only_pilot_not_full_population_or_final_answer_quality` |
| Phase 9 | `toolfailbench_risk_aware_holdout` | ToolFailBench unseen holdout | `one_shot_external_holdout` | yes | `fixed_extension_negative_result_no_posthoc_policy_change` |
| Phase 11 | `bfcl_failure_aware_confirmation` | BFCL content-blind confirmation subset | `one_shot_cross_benchmark_confirmation` | yes | `routing_only_no_tool_or_answer_correctness_no_posthoc_selection` |

## Normalized metrics

`population`은 각 metric의 실제 denominator다. 같은 이름이라도 dataset·role·population이 다르면 직접 순위를
매기지 않는다.

| Experiment | System | Metric | Value | Unit | Population | Role | Context |
|---|---|---|---:|---|---:|---|---|
| `linear_probe_model_selection_validation` | `frozen_probe_candidate_4` | `auroc` | `0.931069658992` | rate | 167 | `selection_primary` | split=model_selection_validation |
| `linear_probe_model_selection_validation` | `frozen_probe_candidate_4` | `log_loss` | `0.415378056377` | loss | 167 | `selection_tiebreak` | split=model_selection_validation |
| `linear_probe_official_test` | `frozen_probe_candidate_4` | `auroc` | `0.918069930256` | rate | 1959 | `primary` | split=official_test |
| `linear_probe_official_test` | `frozen_probe_candidate_4` | `log_loss` | `0.362271081189` | loss | 1959 | `secondary` | split=official_test |
| `linear_probe_official_test` | `frozen_probe_candidate_4` | `accuracy` | `0.842266462481` | rate | 1959 | `descriptive` | split=official_test |
| `linear_probe_official_test` | `frozen_probe_candidate_4` | `binary_coverage` | `0.870666666667` | rate | 2250 | `descriptive` | split=official_test |
| `three_router_common_validation` | `probe` | `balanced_accuracy` | `0.860942249240` | rate | 103 | `paired_descriptive` | population=all_three_binary_common |
| `three_router_common_validation` | `prompt` | `balanced_accuracy` | `0.676671732523` | rate | 103 | `paired_descriptive` | population=all_three_binary_common |
| `three_router_common_validation` | `native` | `balanced_accuracy` | `0.510638297872` | rate | 103 | `paired_descriptive` | population=all_three_binary_common |
| `counting_action_success_pilot` | `native` | `assigned_task_success` | `1.000000000000` | rate | 55 | `descriptive` | — |
| `counting_action_success_pilot` | `native` | `tool_route_count` | `54` | count | 55 | `descriptive` | — |
| `counting_action_success_pilot` | `probe` | `assigned_task_success` | `0.872727272727` | rate | 55 | `descriptive` | — |
| `counting_action_success_pilot` | `probe` | `tool_route_count` | `13` | count | 55 | `descriptive` | — |
| `counting_action_success_pilot` | `prompt` | `assigned_task_success` | `0.545454545455` | rate | 55 | `descriptive` | — |
| `counting_action_success_pilot` | `prompt` | `tool_route_count` | `20` | count | 55 | `descriptive` | — |
| `counting_threshold_sweep` | `frozen_probe` | `assigned_task_success` | `1.000000000000` | rate | 55 | `grid_point_no_winner` | threshold=0.0 |
| `counting_threshold_sweep` | `frozen_probe` | `tool_call_count` | `55` | count | 55 | `grid_point_no_winner` | threshold=0.0 |
| `counting_threshold_sweep` | `frozen_probe` | `assigned_task_success` | `1.000000000000` | rate | 55 | `grid_point_no_winner` | threshold=0.1 |
| `counting_threshold_sweep` | `frozen_probe` | `tool_call_count` | `49` | count | 55 | `grid_point_no_winner` | threshold=0.1 |
| `counting_threshold_sweep` | `frozen_probe` | `assigned_task_success` | `1.000000000000` | rate | 55 | `grid_point_no_winner` | threshold=0.2 |
| `counting_threshold_sweep` | `frozen_probe` | `tool_call_count` | `32` | count | 55 | `grid_point_no_winner` | threshold=0.2 |
| `counting_threshold_sweep` | `frozen_probe` | `assigned_task_success` | `1.000000000000` | rate | 55 | `grid_point_no_winner` | threshold=0.3 |
| `counting_threshold_sweep` | `frozen_probe` | `tool_call_count` | `25` | count | 55 | `grid_point_no_winner` | threshold=0.3 |
| `counting_threshold_sweep` | `frozen_probe` | `assigned_task_success` | `0.981818181818` | rate | 55 | `grid_point_no_winner` | threshold=0.4 |
| `counting_threshold_sweep` | `frozen_probe` | `tool_call_count` | `22` | count | 55 | `grid_point_no_winner` | threshold=0.4 |
| `counting_threshold_sweep` | `frozen_probe` | `assigned_task_success` | `0.872727272727` | rate | 55 | `grid_point_no_winner` | threshold=0.5 |
| `counting_threshold_sweep` | `frozen_probe` | `tool_call_count` | `13` | count | 55 | `grid_point_no_winner` | threshold=0.5 |
| `counting_threshold_sweep` | `frozen_probe` | `assigned_task_success` | `0.836363636364` | rate | 55 | `grid_point_no_winner` | threshold=0.6 |
| `counting_threshold_sweep` | `frozen_probe` | `tool_call_count` | `10` | count | 55 | `grid_point_no_winner` | threshold=0.6 |
| `counting_threshold_sweep` | `frozen_probe` | `assigned_task_success` | `0.727272727273` | rate | 55 | `grid_point_no_winner` | threshold=0.7 |
| `counting_threshold_sweep` | `frozen_probe` | `tool_call_count` | `0` | count | 55 | `grid_point_no_winner` | threshold=0.7 |
| `counting_threshold_sweep` | `frozen_probe` | `assigned_task_success` | `0.727272727273` | rate | 55 | `grid_point_no_winner` | threshold=0.8 |
| `counting_threshold_sweep` | `frozen_probe` | `tool_call_count` | `0` | count | 55 | `grid_point_no_winner` | threshold=0.8 |
| `counting_threshold_sweep` | `frozen_probe` | `assigned_task_success` | `0.727272727273` | rate | 55 | `grid_point_no_winner` | threshold=0.9 |
| `counting_threshold_sweep` | `frozen_probe` | `tool_call_count` | `0` | count | 55 | `grid_point_no_winner` | threshold=0.9 |
| `counting_threshold_sweep` | `frozen_probe` | `assigned_task_success` | `0.727272727273` | rate | 55 | `grid_point_no_winner` | threshold=1.0 |
| `counting_threshold_sweep` | `frozen_probe` | `tool_call_count` | `0` | count | 55 | `grid_point_no_winner` | threshold=1.0 |
| `counting_langgraph_replay` | `frozen_probe_langgraph` | `assigned_task_success` | `0.872727272727` | rate | 55 | `replayed_descriptive` | — |
| `counting_langgraph_replay` | `frozen_probe_langgraph` | `tool_route_count` | `13` | count | 55 | `replayed_descriptive` | — |
| `multistep_probe_transfer` | `frozen_probe` | `step_recall` | `0.281481481481` | rate | 1350 | `primary` | state=teacher_forced |
| `multistep_probe_transfer` | `frozen_probe` | `chain_success` | `0.026666666667` | rate | 450 | `primary` | chain=first_false_negative_terminates |
| `toolfailbench_routing_pilot` | `default_agent` | `route_accuracy` | `0.650000000000` | rate | 40 | `descriptive_no_winner` | population=deterministic_pilot |
| `toolfailbench_routing_pilot` | `probe_router` | `route_accuracy` | `0.875000000000` | rate | 40 | `descriptive_no_winner` | population=deterministic_pilot |
| `toolfailbench_routing_pilot` | `prompt_router` | `route_accuracy` | `0.725000000000` | rate | 40 | `descriptive_no_winner` | population=deterministic_pilot |
| `toolfailbench_risk_aware_holdout` | `default_agent` | `route_accuracy` | `0.618352450469` | rate | 959 | `primary` | cost=FN4_FP1 |
| `toolfailbench_risk_aware_holdout` | `default_agent` | `risk_cost_per_assigned` | `1.055265901981` | cost_per_assigned | 959 | `primary` | cost=FN4_FP1 |
| `toolfailbench_risk_aware_holdout` | `prompt_router` | `route_accuracy` | `0.638164754953` | rate | 959 | `primary` | cost=FN4_FP1 |
| `toolfailbench_risk_aware_holdout` | `prompt_router` | `risk_cost_per_assigned` | `1.378519290928` | cost_per_assigned | 959 | `primary` | cost=FN4_FP1 |
| `toolfailbench_risk_aware_holdout` | `probe_router` | `route_accuracy` | `0.888425443170` | rate | 959 | `primary` | cost=FN4_FP1 |
| `toolfailbench_risk_aware_holdout` | `probe_router` | `risk_cost_per_assigned` | `0.299270072993` | cost_per_assigned | 959 | `primary` | cost=FN4_FP1 |
| `toolfailbench_risk_aware_holdout` | `risk_aware_router` | `route_accuracy` | `0.812304483837` | rate | 959 | `primary` | cost=FN4_FP1 |
| `toolfailbench_risk_aware_holdout` | `risk_aware_router` | `risk_cost_per_assigned` | `0.681960375391` | cost_per_assigned | 959 | `primary` | cost=FN4_FP1 |
| `bfcl_failure_aware_confirmation` | `probe_router` | `route_accuracy` | `0.549060542797` | rate | 479 | `fixed_policy_confirmation` | cost=FN4_FP1, evaluation=routing_only |
| `bfcl_failure_aware_confirmation` | `probe_router` | `risk_cost_per_assigned` | `0.638830897704` | cost_per_assigned | 479 | `fixed_policy_confirmation` | cost=FN4_FP1, evaluation=routing_only |
| `bfcl_failure_aware_confirmation` | `prompt_router` | `route_accuracy` | `0.847599164927` | rate | 479 | `fixed_policy_confirmation` | cost=FN4_FP1, evaluation=routing_only |
| `bfcl_failure_aware_confirmation` | `prompt_router` | `risk_cost_per_assigned` | `0.327766179541` | cost_per_assigned | 479 | `fixed_policy_confirmation` | cost=FN4_FP1, evaluation=routing_only |
| `bfcl_failure_aware_confirmation` | `risk_aware_router` | `route_accuracy` | `0.716075156576` | rate | 479 | `fixed_policy_confirmation` | cost=FN4_FP1, evaluation=routing_only |
| `bfcl_failure_aware_confirmation` | `risk_aware_router` | `risk_cost_per_assigned` | `0.340292275574` | cost_per_assigned | 479 | `fixed_policy_confirmation` | cost=FN4_FP1, evaluation=routing_only |

## Reading rules

1. Model-selection validation은 candidate 선택에 이미 쓰였으므로 independent test가 아니다.
2. Official-test result는 이 local independent protocol 안에서만 one-shot이며 official code reproduction이 아니다.
3. Counting success는 bounded action set이고 LangGraph 값은 같은 result의 orchestration replay다.
4. Multi-step chain success는 teacher-forced routing이며 end-to-end tool success가 아니다.
5. ToolFailBench Phase 8은 40행 descriptive pilot, Phase 9만 고정 extension의 959행 one-shot holdout이다.
6. Threshold sweep는 11개 점을 모두 보이며 winner를 선택하지 않는다.
7. BFCL Phase 11은 content-blind하게 고른 479행 routing-only confirmation이며 tool execution이나 answer correctness가 아니다.
8. ToolFailBench와 BFCL 수치의 방향이 달라도 population을 합치거나 사후 policy winner를 선택하지 않는다.

Predecessor catalog JSON SHA-256: `7c971d976e90851e7130dd1d854c55c980a2a9bcf2120b483a8446a42b5e9ca5`
Source inventory SHA-256: `848d8e1780550dacb2a3b3102c9e64a8c6f6162796c4fcfbf5f2f77a2f8f74ff`
Catalog semantic SHA-256: `3ecc88ec0b08f68afcdf2f11e8511a9b273ef239ec206869bf8ef809ce27c9c3`
