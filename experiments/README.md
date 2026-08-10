# Experiments

baseline, probe, threshold sweep, multi-step, external validation 결과를 보관할 위치다.

`local/`에는 Git에서 제외되는 행별 report·tensor를 두고, `manifests/`와 각 phase 디렉터리에는 local artifact의 SHA, contract, 실행 source·lock·runtime과 raw-free aggregate evidence를 추적한다. 현재 single-hop probe, official-test, 세 router baseline, threshold, workflow, multi-step transfer 결과가 있다. Report와 evidence는 benchmark나 보편적인 tool-necessity ground truth가 아니다. Instruction, gold answer, rendered prompt, token array와 decoded model output은 tracked 결과에 저장하지 않는다.

`multistep/qwen3_1_7b_multistep_probe_transfer.v1.md`는 committed Phase 7 evidence에서 새 metric 계산 없이 결정적으로 생성한 routing-only 보고서다. Oracle tool name/execution을 가정하므로 end-to-end task success로 해석하지 않는다.

`external_validation/qwen3_1_7b_toolfailbench_routing_pilot.v2.md`는 committed Phase 8 evidence에서 새 metric 계산 없이 결정적으로 생성한 40-row routing-only 보고서다. Tool을 실행하거나 failure-mode final answer를 판정한 end-to-end 결과가 아니다.

Phase 1-D verifier는 report 구조와 state 전이를 검사하고 tracked digest로 사후 변경을 탐지한다. 폐기한 raw output의 숫자 정답이나 2-round prompt lineage를 다시 계산하지는 않는다.

연구 실험을 시작할 때 artifact 보존 정책을 별도로 정하고, 최소한 model·dataset revision, seed, config, timestamp, Git commit을 결과와 연결한다.
