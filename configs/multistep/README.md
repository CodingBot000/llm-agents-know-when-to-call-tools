# Multi-step evaluation configs

`multi_hop` 입력의 출처, 3-step state 전이, single-hop probe transfer, 실패 누적 분석을 실행 전에 고정한다.

첫 `when2tool_multihop_source.v1.json`은 실제 fixed resolve endpoint의 `*.hf.co` HTTPS redirect를 너무 좁게 표현했다. Row 접근 전에 이를 발견했으므로 v1은 원 기록으로 보존하고 `when2tool_multihop_source.v2.json`이 초기 `huggingface.co` 요청, HTTPS `*.hf.co` redirect, 두 exact Parquet SHA를 함께 강제한다. 이 계약은 source schema와 row-count 기대값만 사전등록하며, row 내용·probe score·성능 metric은 읽거나 계산하지 않는다.

V2 source index는 계약대로 630행과 3-step 구조를 확인해 통과했다. 다음 config는 이 committed source manifest를 predecessor로 사용해 step별 prompt/state, threshold `0.5`, termination, failure propagation과 비교 metric을 score 관찰 전에 고정한다.
