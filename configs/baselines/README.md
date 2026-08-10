# Baseline contracts

Probe를 사용하지 않는 비교 기준을 실제 model generation이나 metric 관찰 전에 고정한다.

`qwen3_1_7b_native_tool_choice_validation.v1.json`은 Phase 2의 첫 decision-only baseline이다.
고정 Qwen3-1.7B가 neutral/current prompt와 task별 tool schema를 보고 well-formed native tool call을
내면 1, non-empty direct response를 내면 0으로 분류한다. Malformed·ambiguous·length-limit 결과는
null로 유지하고 coverage를 보고한다. Validation 180행 중 behavioral binary label 167행만
classification metric에 사용하며, 실제 tool execution·task-success 평가·prompt search는 하지 않는다.
