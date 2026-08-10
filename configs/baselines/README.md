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
