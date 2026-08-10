# Multi-step evaluation configs

`multi_hop` 입력의 출처, 3-step state 전이, single-hop probe transfer, 실패 누적 분석을 실행 전에 고정한다.

첫 단계인 `when2tool_multihop_source.v1.json`은 When2Tool 고정 revision의 두 Parquet shard만 허용한다. 이 계약은 source schema와 row-count 기대값만 사전등록하며, row 내용·probe score·성능 metric은 읽거나 계산하지 않는다.
