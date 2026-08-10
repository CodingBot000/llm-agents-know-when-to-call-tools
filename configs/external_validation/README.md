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
