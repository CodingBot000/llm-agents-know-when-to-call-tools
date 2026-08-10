# Baseline contracts

Probe를 사용하지 않는 비교 기준을 실제 model generation이나 metric 관찰 전에 고정한다.

`qwen3_1_7b_native_tool_choice_validation.v1.json`은 Phase 2의 첫 decision-only baseline이다.
고정 Qwen3-1.7B가 neutral/current prompt와 task별 tool schema를 보고 well-formed native tool call을
내면 1, non-empty direct response를 내면 0으로 분류한다. Malformed·ambiguous·length-limit 결과는
null로 유지하고 coverage를 보고한다. Validation 180행 중 behavioral binary label 167행만
classification metric에 사용하며, 실제 tool execution·task-success 평가·prompt search는 하지 않는다.

후속 fixed-path runner는 사전등록 commit의 clean descendant에서만 동작하고 첫 generation 전에 durable
marker를 기록한다. `verify-input`, one-shot `run`, structural `verify` 외의 command나 path override는
없다. Decoded text·tool arguments는 저장하지 않고 local ignored result에는 bounded 0/1/null observation,
tracked evidence에는 aggregate coverage·metric·hash만 남긴다.

`qwen3_1_7b_probe_vs_native_validation.v1.json`은 위 native result와 이미 선택된 train-only linear probe를
같은 validation 행에서 비교하기 전에 paired population·coverage·balanced-accuracy difference·correctness
discordance·descriptive exact McNemar 규칙을 고정한다. Probe refit·threshold 변경, native regeneration,
tool execution은 허용하지 않는다.

`qwen3_1_7b_prompt_router_validation.v1.json`은 Phase 2의 두 번째 probe-free baseline이다. 원 계획의
prompt-router 예시에서 단일 system/user template를 고정하고 task instruction과 task별 tool schema를
text로 보여 준 뒤, 정확히 `TOOL` 또는 `DIRECT`만 허용한다. Native/paired 결과를 이미 본 사실은 숨기지
않되 prompt candidate comparison은 0회이며, 실제 prompt-router generation·metric 전에 별도 namespace,
null·coverage·metric·one-shot persistence 규칙을 고정한다.

후속 runner는 `verify-input`, one-shot `run`, structural `verify`만 제공하고 first generation 전
durable marker, warning/crash 후 no-retry, exclusive local publish와 raw-free aggregate evidence를 강제한다.
Raw prompt·output·tool schema는 artifact에 저장하지 않고 per-row 0/1/null과 finish metadata만 local
ignored result에 남긴다.

`qwen3_1_7b_counting_routing_pilot.v1.json`은 decision-only 결과 다음의 bounded task-success pilot을
사전등록한다. Validation CountingEnv binary-valid 55행 모두에 shared tool-action generation을 한 번씩
수행하고, 세 frozen router는 같은 tool outcome을 사용한다. DIRECT는 frozen behavioral label을
counterfactual outcome으로 재사용한다. Primary denominator는 항상 55이며 router null·parse·execute 실패를
제외하지 않는다. `combination`·`factorial`·`permutation`만 bounded local Python으로 실행하고 network,
dynamic code, official test, router 변경, direct regeneration, tool-result 뒤 두 번째 LLM call은 금지한다.
