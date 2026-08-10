# External validation configs

When2Tool 밖의 benchmark에서 frozen routing mechanism을 평가하기 전에 source, population, metric, 실행 경계를
고정한다. Raw task/prompt/tool payload와 per-row prediction은 tracked config·evidence에 넣지 않는다.

- `toolfailbench_source.v1.json`: ToolFailBench official GitHub commit과 15개 v5 source blob, 1,000행 기대값,
  marker-before-access/no-retry/raw-free source-index 경계를 고정한다. 계약 전 검색 preview로 이미 노출된
  `RI-FIN-001`은 이후 primary metric과 failure sampling에서 제외한다.
