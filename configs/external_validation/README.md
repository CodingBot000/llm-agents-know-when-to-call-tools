# External validation configs

When2Tool 밖의 benchmark에서 frozen routing mechanism을 평가하기 전에 source, population, metric, 실행 경계를
고정한다. Raw task/prompt/tool payload와 per-row prediction은 tracked config·evidence에 넣지 않는다.

- `toolfailbench_source.v1.json`: ToolFailBench official GitHub commit과 15개 v5 source blob, 1,000행 기대값,
  marker-before-access/no-retry/raw-free source-index 경계를 고정한다. 계약 전 검색 preview로 이미 노출된
  `RI-FIN-001`은 이후 primary metric과 failure sampling에서 제외한다.
- `toolfailbench_routing_pilot.v1.json`: 사전 노출 행을 먼저 제외하고 5 domains × 4 modes에서 hash 순위가 가장
  작은 2행씩 고르는 40행 routing-only pilot을 model output 관찰 전에 고정한다. Default route, exact prompt router,
  frozen probe-v2 candidate 4를 같은 행에서 비교하되 tool execution·최종답변 failure detection·winner selection은 하지
  않는다. Materialization evidence를 별도 commit한 뒤에만 no-fit evaluation을 허용한다.
- `toolfailbench_routing_pilot_materialization_recovery.v2.json`: v1 materialization이 공용 Qwen runtime schema와 다른
  validator key/device를 요구해 게시 전 실패한 뒤, 보존 candidate exact bytes를 재생성 없이 검증·증거화하는 별도
  recovery를 고정한다. 유일한 correction은 `error_msgs`와 `parameter_devices=["mps"]`이며 source candidate와
  generation·feature·router·probe·threshold·metric 정책은 바꾸지 않는다.
- `toolfailbench_routing_pilot_evaluation.v2.json`: committed recovery evidence와 original candidate를 기존 v1
  evaluation policy에 연결한다. Original contract의 metrics·routers·runtime·selection·study boundary를 canonical
  subtree hash로 exact 상속하며 candidate 4, threshold 0.5, null 포함 metric과 no-winner 경계를 바꾸지 않는다.
- `toolfailbench_risk_aware_holdout.v1.json`: 이미 관찰한 40행 pilot과 사전 노출 1행을 제외한 model-output-unseen
  959행을 Phase 9 holdout으로 고정한다. Probe `≤0.2` direct, `≥0.8` tool, 중간은 fixed prompt router로 2차 확인하고
  prompt null은 tool fail-safe로 보내는 FN:FP=4:1 risk policy를 holdout output 전에 사전등록한다.
- `bfcl_failure_aware_confirmation_source.v1.json`: 이미 개발·분석에 사용한 ToolFailBench를 재사용하지 않고,
  BFCL official dataset revision `61fc0608…`의 `irrelevance`와 네 tool-positive source blob을 새 독립 confirmation
  population으로 고정한다. 계약 전 검색 preview에 노출된 `irrelevance_62`는 영구 제외하고, 나머지 direct 239행
  전부와 각 positive category에서 ID 기반 SHA-256 순위 60행씩을 고르는 479행 규칙을 task body·model output·metric
  관찰 전에 사전등록했다. Committed runner와 synthetic fixture 검증 뒤 다섯 pinned blob 1,240행을 one-shot으로
  materialize했고, 사전등록 selection 479행과 raw-free manifest를 고정했다. 이 source 단계에서는 model·probe·failure-aware
  policy·metric·tool/final-answer 평가는 수행하지 않았다.
- `bfcl_failure_aware_confirmation.v1.json`: 위 479행을 대상으로 frozen probe-v2 candidate 4, exact prompt router,
  ToolFailBench 전에 고정했던 `≤0.2` direct / `≥0.8` tool / 열린 구간 prompt-secondary risk policy를 그대로 적용한다.
  BFCL의 `dict`·`float`·`any` schema vocabulary를 OpenAI function wrapper로 결정적으로 정규화하고, tokenizer-only
  진단에서 probe/prompt 최대 길이 `1,010/858` tokens와 8,192-token 초과 0행을 model output 전에 고정했다.
  Primary metric은 `(4*FN+FP)/479`이며 null은 target이 tool이면 FN, direct이면 FP로 보수적으로 센다. Threshold·prompt·
  winner 선택, fit/refit, tool execution, BFCL answer correctness 주장은 금지한다. ToolFailBench에서 risk-aware가 probe보다
  나빴던 기존 부정적 결과도 prior observation으로 명시한다.
