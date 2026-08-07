# Experiments

baseline, probe, threshold sweep, multi-step, external validation 결과를 보관할 위치다.

아직 연구 성능 실험은 수행하지 않았다. `local/`에는 Git에서 제외되는 machine별 연결성 smoke report만 둔다. `manifests/`에는 local report의 SHA, contract, 실행 source·lock·runtime을 연결하는 metadata-only evidence를 추적한다. Report와 evidence는 benchmark나 보편적인 tool-necessity ground truth가 아니다. Instruction, gold answer, rendered prompt, token array와 decoded model output은 저장하지 않는다.

Phase 1-D verifier는 report 구조와 state 전이를 검사하고 tracked digest로 사후 변경을 탐지한다. 폐기한 raw output의 숫자 정답이나 2-round prompt lineage를 다시 계산하지는 않는다.

연구 실험을 시작할 때 artifact 보존 정책을 별도로 정하고, 최소한 model·dataset revision, seed, config, timestamp, Git commit을 결과와 연결한다.
