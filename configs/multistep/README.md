# Multi-step evaluation configs

`multi_hop` 입력의 출처, 3-step state 전이, single-hop probe transfer, 실패 누적 분석을 실행 전에 고정한다.

첫 `when2tool_multihop_source.v1.json`은 실제 fixed resolve endpoint의 `*.hf.co` HTTPS redirect를 너무 좁게 표현했다. Row 접근 전에 이를 발견했으므로 v1은 원 기록으로 보존하고 `when2tool_multihop_source.v2.json`이 초기 `huggingface.co` 요청, HTTPS `*.hf.co` redirect, 두 exact Parquet SHA를 함께 강제한다. 이 계약은 source schema와 row-count 기대값만 사전등록하며, row 내용·probe score·성능 metric은 읽거나 계산하지 않는다.

V2 source index는 계약대로 630행과 3-step 구조를 확인해 통과했다. 다음 config는 이 committed source manifest를 predecessor로 사용해 step별 prompt/state, threshold `0.5`, termination, failure propagation과 비교 metric을 score 관찰 전에 고정한다.

`qwen3_1_7b_multistep_probe_transfer.v1.json`은 그 다음 경계를 고정한다. Test 450행만 3개 state로 펼쳐 총
1,350개를 평가하고 train 180행 score는 금지한다. Step 1은 original instruction, step 2/3은 완료된 gold observation만
canonical JSON으로 누적한 neutral/current prompt다. Frozen probe candidate 4 (`C=0.0001`)와 threshold `0.5`를 그대로
사용하며 refit·selection·threshold search를 하지 않는다. 모든 step target은 tool로 두되 이는 source가 독립적인
per-step binary label을 제공해서가 아니라 3-step tool task를 평가하기 위한 project operational target임을 명시한다.
Chain success는 oracle tool execution을 가정한 세 번의 routing 성공이며 end-to-end agent success가 아니다.

이 계약을 소비하는 runner는 두 환경으로 분리한다. Root 환경은 27-state preflight와 1,350-state hidden feature만 만들고,
`probe_v2` 환경은 saved scaler/candidate 4의 수동 logit replay만 수행한다. Preflight는 prediction 분포나 성능 metric을
tracked evidence에 남기지 않고 finite/no-warning 여부만 판정하며, 통과 evidence를 별도 commit하기 전에는 full feature
materialization을 시작할 수 없다. Runner 구현·합성 검증 단계에서는 production tokenizer/model/score/metric을 실행하지 않는다.
