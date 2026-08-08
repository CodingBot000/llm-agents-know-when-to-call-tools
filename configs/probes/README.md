# Probe Configs

`qwen3_1_7b_single_hop900_linear_probe.v1.json`은 최초의
`project_independent_validation_v1` linear-probe baseline을 실행하기 전에 다음을
고정한다.

- Phase 1-G readiness evidence와 exact compact artifact hashes
- Binary-valid train 602행, model-selection validation 167행
- Null 121행과 development smoke 12행 제외
- 29×2,048 hidden feature의 C-order 59,392차원 flatten
- Train-only FP64 `StandardScaler` 1회와 double scaling 금지
- scikit-learn 1.9.0 L2 `LogisticRegression(lbfgs)` candidate 6개
- Warning·미수렴·non-finite candidate가 하나라도 있으면 전체 실행 실패
- Validation AUROC, log loss, 더 작은 C 순서의 사전 고정 selection
- Threshold `0.5`, one-class/zero-denominator metric의 `null` 처리
- 선택된 train-only candidate 보존과 post-selection refit 금지
- Official test 접근·threshold sweep·논문 수치 맞춤 금지

이 config는 label 분포와 materialization 결과를 이미 확인한 뒤 작성했다. 따라서
label-blind 사전등록은 아니지만, probe fit·prediction·metric을 한 번도 계산하기 전의
performance-blind 사전등록이다. Config authoring과 verify는 실제 모델을 학습하지 않는다.
