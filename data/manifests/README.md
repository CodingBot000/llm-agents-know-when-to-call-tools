# Data manifests

다운로드한 원본 data를 Git에 넣지 않고 source revision, checksum, row identity와 전처리 lineage를 작은 JSON으로 추적한다.

`when2tool_multi_hop_source.v2.json`은 Phase 7의 고정 `multi_hop` train/test shard SHA, exact schema, 630행의 split/environment/difficulty aggregate와 local row-hash index reference를 기록한다. Instruction, answer, steps, parameters, tools, tags와 task ID 배열은 포함하지 않는다.

`bfcl_failure_aware_confirmation_source.v1.json`은 pinned BFCL revision의 다섯 source blob 1,240행과 content-blind 479행 selection의 aggregate·digest·Git provenance를 기록한다. Task ID 배열, query, function/tool schema, answer와 raw row는 포함하지 않는다.
