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
