# Ablation configs

이 디렉터리는 이미 동결된 baseline에서 한 요소만 바꾸는 ablation 규칙을 수치 실행 전에 고정한다. Ablation은 어떤
구성 요소가 결과에 영향을 주는지 기술하기 위한 비교이며, 결과를 본 뒤 새 production winner나 policy를 고르는 단계가
아니다.

- `qwen3_1_7b_single_layer_probe_validation.v1.json`: 기존 all-layer probe를 관찰된 reference로 보존하고,
  hidden-state tuple index `14`와 `28`을 각각 train-only `StandardScaler` + fixed `C=0.0001` linear probe로 비교하는
  Phase 12 validation-only contract. Validation 167행만 사용하며 29-layer sweep, C/threshold 재선택, official-test 접근과
  production router 변경을 금지한다.
- `qwen3_1_7b_layer_probe_ablation_recovery.v2.json`: production final publish 뒤 structural verifier가 40자리 Git SHA-1을
  64자리 SHA-256으로 검사한 terminal failure를 위한 verifier-only recovery contract. Git object/content hash algorithm 구분만
  허용하며 original production command retry, final 수정, source tensor load, fit/refit/rescore와 metric/policy 변경을 금지한다.
