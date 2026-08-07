# Result Evidence Manifests

Git에서 제외되는 local report의 정확한 SHA와 그 생성에 사용한 model·dataset·protocol, project source, `uv.lock`, runtime metadata를 연결한다.

Phase 1-D evidence는 generation과 같은 process에서 원자 작성된다. Verifier는 report 구조·state 전이와 digest 연결을 확인하지만, 저장하지 않은 raw model output의 숫자 정답이나 multi-round prompt를 재생하지 않는다. 따라서 이 manifest는 post-generation drift를 탐지하는 provenance anchor이지 raw trace나 연구 성능 결과가 아니다.

Phase 1-E evidence는 full hidden-state extraction 시작 전에 model·dataset·predecessor·feature protocol, 실행 source와 `uv.lock` hash를 캡처한다. 종료 시 같은지 검사한 뒤 ignored Safetensors와 report의 hash를 연결한다. Verifier는 tensor schema·dtype·shape·ID·layer order·finiteness와 저장된 bytes를 다시 검사하지만 model forward를 재실행해 activation을 재계산하지 않는다.
