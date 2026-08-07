# Materialization Configs

Probe 학습에 앞서 전체 source row의 behavioral label과 hidden feature를 만드는 계약을 둔다.

`qwen3_1_7b_single_hop900.v1.json`은 다음을 고정한다.

- 고정 When2Tool train 900행과 Phase 1-F 역할 assignment
- 15 environments, independently authored 33-tool interface catalog hash
- label prompt/parser/scorer와 neutral feature prompt의 분리
- label·feature 입력 900개의 aggregate count/hash metadata (행별 metadata,
  token array와 prompt 원문은 미저장)
- environment × difficulty 45 shards, shard당 20행
- label-blind 15-task preflight와 full run 전 성공 조건
- `0/1/null`, null 비재배치, train/validation 양 class readiness gate
- official test 미접근과 probe 학습 제외 경계

이 config를 작성·검증하는 단계는 tokenizer만 사용한다. 실제 model generation, hidden-state extraction 또는 probe 학습이 성공했다는 뜻이 아니다.
