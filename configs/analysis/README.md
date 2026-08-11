# Analysis configs

이 디렉터리는 결과를 이미 본 뒤 수행하는 exploratory analysis도 실행 전에 질문·입력·계산식·출력·해석 경계를
고정하기 위한 계약을 보관한다. `exploratory`는 자유로운 결론 선택을 뜻하지 않는다. 이미 관찰한 사실을 명시하고,
새 policy 선택·causal claim·cross-population ranking과 row-level 원문 반출을 금지한다.

- `toolfailbench_bfcl_risk_aware_divergence.v1.json`: ToolFailBench와 BFCL에서 risk-aware 효과 방향이 달라진 위치를
  committed raw-free aggregate만으로 분해하기 위한 result-informed post-hoc contract. Same-row turnover, direct/tool
  contribution, source-native subgroup contribution, uncertainty-band composition을 고정하며 두 population을 합치지 않는다.
- `toolfailbench_bfcl_risk_aware_divergence_verifier_correction.v2.json`: 보존 result의 최초 verifier가 canonical mapping
  key order와 preregistered tuple order를 혼동한 뒤 작성한 verifier-only correction contract. Mapping order만 비의미화하고
  exact key/per-key SHA, Git tree/blob/ancestry, 원래 산술·renderer·result bytes를 그대로 고정한다.
