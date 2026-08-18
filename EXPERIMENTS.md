# Experiment portfolio

이 문서는 프로젝트의 대표 실험을 reviewer가 빠르게 읽을 수 있게 정리한 **결과 지도**다. 숫자의 canonical source는
[`experiments/evaluation/catalog.v2.json`](experiments/evaluation/catalog.v2.json)이며, 아래 표는 서로 다른 population을
leaderboard 하나로 합치지 않는다.

## 핵심 질문과 답

1. **Qwen3-1.7B hidden state에서 tool necessity를 선형으로 읽을 수 있는가?**  
   독립 local protocol의 one-shot official test에서 frozen train-only linear probe AUROC는 `0.918069930256`이었다.
2. **그 신호가 기존 router보다 validation에서 유용한가?**  
   세 router가 모두 binary-valid인 103행에서 balanced accuracy는 probe `0.860942249240`, prompt `0.676671732523`,
   native `0.510638297872`였다. 이 validation은 독립 test가 아니다.
3. **Single-hop probe가 multi-hop으로 그대로 transfer되는가?**  
   Teacher-forced 1,350 state의 step recall은 `0.281481481481`, 450 chain success는 `0.026666666667`로 급락했다.
4. **Cross-domain external routing에서도 유지되는가?**  
   ToolFailBench 959-row fixed holdout에서 frozen probe route accuracy는 `0.888425443170`, 4:1 risk cost는
   `0.299270072993`였다.
5. **Uncertainty band에서 prompt secondary를 쓰면 더 안전한가?**  
   아니었다. 사전 고정한 risk-aware extension은 accuracy `0.812304483837`, cost `0.681960375391`로 probe보다 나빴다.
6. **그 부정적 결과가 다른 benchmark에서도 같은 방향으로 재현되는가?**
   아니었다. BFCL 479-row confirmation에서 risk-aware는 probe보다 accuracy와 4:1 cost가 좋았지만, fixed prompt
   router보다 accuracy와 cost가 나빴다. Population을 합쳐 winner를 다시 고르지 않는다.

## Phase 12 fixed layer ablation 결과

기존 all-layer validation 결과를 이미 본 상태이므로 다음 비교를 독립 확인이라고 부르지 않는다. 수치 실행 전에
hidden-state tuple index `14`와 `28`, train-only scaler, fixed `C=0.0001`, validation 167행, AUROC primary와
single-layer-minus-all-layer delta를 contract SHA `abb92955…`로 고정했다. 두 single-layer fit·metric, official-test 접근,
29-layer sweep과 representation winner 선택은 contract 시점에 모두 0회였다. 현재도 official-test 접근, 29-layer sweep,
representation winner 선택은 0회다. Fixed runner는 합성 `[rows,29,2048]` tensor로 두 fit과
saved-state replay를 검증한 뒤 clean commit에서 metadata-only `verify-input=start`를 통과했다. Production one-shot은 정확히
한 번 실행돼 fit·saved-state replay·final publish까지 끝났지만, structural verifier가 Git SHA-1과 SHA-256 길이를 혼동해
tracked result evidence 게시 전에 fail-closed됐다. Final 3파일은 보존했고 metric 값은 아직 읽거나 해석하지 않았다. 같은
command를 재실행하지 않으며 SHA algorithm 구분만 허용하는 recovery v2 계약과 검증이 끝날 때까지 결과를 표에 추가하지 않는다.
Recovery v2 contract SHA `cccc06fc…`는 Git object 4개 field만 SHA-1/40hex로 검사하고 모든 content·semantic digest는
SHA-256/64hex로 유지한다. Recovery 중 source tensor load·fit·score 재계산을 금지하며, preserved aggregate를 읽기 전 별도
marker와 recovery provenance를 요구한다. Contract 시점에는 metric value read와 recovery runner 구현이 모두 0회다.
그 contract를 소비하는 fixed recovery runner는 이제 synthetic fixture에서 구현·검증됐다. 별도 recovery marker 이후에만
corrected structural verifier가 stored aggregate를 읽고, original 세 파일은 hash·inode·mtime까지 불변이며 recovery 중
source tensor load·fit·score는 0회다. Final-only evidence 복구와 post-recovery no-fit strict replay도 분리했다. Production
`recover-evidence`는 clean runner commit에서 정확히 한 번 성공했고 structural verify와 saved-parameter strict replay도
PASS했다. Recovery 중 original production command 재호출, source tensor load, fit, rescore는 0회였다.

| Representation | Tuple index | Validation AUROC | Δ vs all-layer | Validation log loss | Δ vs all-layer | Accuracy | Balanced accuracy | Confusion `(TN,FP,FN,TP)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Middle single layer | 14 | `0.892888370737` | `-0.038181288254` | `0.617497909766` | `+0.202119853389` | `0.574850299401` | `0.513698630137` | `(2,71,0,94)` |
| Last single layer | 28 | `0.811570970563` | `-0.119498688429` | `0.620778372885` | `+0.205400316507` | `0.604790419162` | `0.547945205479` | `(7,66,0,94)` |

두 single-layer는 fixed validation에서 all-layer reference보다 AUROC가 낮고 log loss가 높았다. 두 confusion 모두 FN이 0인
대신 FP가 많아 threshold `0.5`에서 tool 쪽으로 강하게 치우쳤다. AUROC ranking과 thresholded accuracy는 서로 다른 성질이므로
last layer의 accuracy가 조금 높다는 사실을 더 좋은 representation이라는 winner 선택으로 바꾸지 않는다. 이 결과는 이미 본
validation을 다시 사용한 `result_informed_validation_only_descriptive_ablation`이며 official-test confirmation, production
representation 변경, causal/mechanistic claim이 아니다. Evidence file SHA-256은
`279cecb691ad63d46ba75e4ba32ac8a04b5409b9405754ec7399f6d734155768`, semantic SHA-256은
`81159f8316914e8c6143c6082de7eadb38551f84a1b79277723011b773e3e7dd`다.

## 실험 지도

| Stage | Population | 역할 | 대표 결과 | 해석 경계 |
|---|---|---|---|---|
| Linear-probe validation | 167 binary-valid | model selection | AUROC `0.931069658992` | C 선택에 사용, unbiased 아님 |
| Linear-probe official test | 1,959 binary-valid / 2,250 assigned | one-shot independent test | AUROC `0.918069930256`, accuracy `0.842266462481`, coverage `0.870666666667` | 독립 local protocol, official code reproduction 아님 |
| Three-router validation | 103 common rows | paired descriptive | BA probe/prompt/native `0.861 / 0.677 / 0.511` | validation common denominator |
| Counting action pilot | 55 assigned | bounded action success | success native/probe/prompt `1.000 / 0.873 / 0.545` | 계산 도구가 항상 맞는 작은 pilot |
| Threshold sweep | 55 assigned × 11 thresholds | descriptive trade-off | 모든 point 공개, winner 없음 | 이미 본 validation |
| LangGraph replay | 55 assigned | orchestration replay | success `0.872727272727`, tool route 13 | 새 성능 추정 아님 |
| Multi-step transfer | 1,350 states / 450 chains | external transfer | step `0.281481481481`, chain `0.026666666667` | teacher-forced routing, end-to-end tool success 아님 |
| ToolFailBench pilot | 40 rows | descriptive external pilot | accuracy default/probe/prompt `0.650 / 0.875 / 0.725` | routing-only, no winner |
| ToolFailBench holdout | 959 rows | one-shot external holdout | probe `0.888425443170`; risk-aware `0.812304483837` | fixed extension의 부정적 결과 |
| BFCL confirmation | 479 rows | one-shot cross-benchmark confirmation | accuracy probe/prompt/risk `0.549060542797 / 0.847599164927 / 0.716075156576` | routing-only, tool/answer correctness 없음, no winner |
| Cross-benchmark divergence | aggregate 959 + 479 | result-informed post-hoc descriptive | first verify fail-closed 뒤 mapping-order-only v2 corrected replay PASS | risk-aware−probe accuracy/cost Δ: TFB `-0.076120959333 / +0.382690302398`, BFCL `+0.167014613779 / -0.298538622129`; pooled effect·winner 없음 |
| Phase 12 single-layer ablation | validation binary-valid 167 | result-informed validation-only descriptive | middle-14 AUROC `0.892888370737`, last-28 `0.811570970563` | all-layer 대비 각각 `-0.038181288254` / `-0.119498688429`; no winner/policy change |
| Calculator live multi-step pilot | CalculatorEnv fixed preflight 3 tasks / 9 steps | result-informed bounded live tool execution | task success `0/3`, completed steps `2/9`, tool correct `2/2` | all 3 terminal tool-skip; N=3, no final-answer generation/generalization claim |
| Oracle final-answer diagnostic | Same Calculator 3 tasks, oracle all-tool | downstream diagnostic control | exact `0/3`, format failure `3/3`, Result-Ignore/Fabrication `0/0` | strict tag protocol result; oracle is not deployable policy, N=3 |

## 중요한 부정적 결과

### Multi-step representation shift

Single-hop neutral instruction에서 학습한 all-layer representation은 completed tool observation이 포함된 뒤 step에서 잘 transfer되지
않았다. 이는 앞 step의 잘못된 route가 prompt를 오염시킨 결과가 아니다. 세 state를 gold observation으로 teacher-force했기
때문이다. 자세한 구분은 catalog의 `teacher_forced_routing_chain_not_end_to_end_tool_success` 경계를 따른다.

### Risk-aware extension의 역효과

Risk-aware router는 uncertainty band에서 fixed prompt router가 probe 결정을 덮어쓰게 했다. 180 error 중 171개가 이 branch에
있었고, probe-correct 121행을 잃는 동안 probe error 48행만 고쳤다. 상세 분해는 [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md)에
있다. 이 holdout을 보고 threshold나 prompt를 다시 고르지 않았다.

### Live tool chain의 routing survival

CalculatorEnv preflight 3개에서 실제 arithmetic tool output은 `2/2` 모두 맞았지만 task success는 `0/3`이었다. Easy는 step 1,
medium/hard는 step 2에서 frozen probe가 direct로 route해 chain이 종료됐다. Assigned 9 steps 중 2개만 완료됐다. Tool executor
정확도와 end-to-end chain success가 다른 metric임을 작은 live pilot에서 직접 확인했다.

## 재현 명령

```bash
# Exact committed source 검증과 catalog 읽기
uv run --locked --offline python scripts/evaluate.py verify --offline
uv run --locked --offline python scripts/evaluate.py list --offline
uv run --locked --offline python scripts/evaluate_v2.py verify --offline
uv run --locked --offline python scripts/evaluate_v2.py list --offline

# Clean checkout에서 가능한 portable checks
uv run --locked --offline python scripts/check.py portable --offline

# Local ignored experiment artifact까지 가진 workstation의 전체 checks
uv run --locked --offline python scripts/check.py full --offline
```

Portable Docker는 clean correction source `19730d8a…`에서 `linux/arm64`로 실제 build/run했다. BuildKit context는 `8.58 MB`,
build-time과 runtime network-none portable suite는 각각 `164/164` PASS했으며 image digest는 `sha256:04d8d91d…`다. 이는
benchmark production run이나 official-test 접근이 아니라 재현 환경 검증이다. Exact input/output provenance는
[`phase14_docker_portable_verification.v1.json`](experiments/manifests/phase14_docker_portable_verification.v1.json)에 있다.

## 증거 경계

- Tracked result/evidence는 aggregate와 hash 중심이며 raw prompt, answer, hidden value, per-row probability를 넣지 않는다.
- Local ignored artifact는 strict replay와 forensic verification에 사용하지만 Git에 게시하지 않는다.
- Validation, official test, pilot, holdout, post-hoc analysis의 역할을 바꾸지 않는다.
- Threshold·prompt·winner를 결과를 본 뒤 다시 선택하지 않는다.
- Catalog v1은 immutable predecessor로 유지하고 v2는 committed BFCL aggregate만 추가한다.
- ToolFailBench와 BFCL의 risk-aware 효과 방향이 달라도 cross-population ranking이나 새 policy 선택으로 바꾸지 않는다.
- Phase 12 layer ablation은 이미 관찰한 all-layer validation을 reference로 쓰는 result-informed descriptive 비교다. Middle/last
  single-layer 결과를 official-test confirmation이나 production representation 선택으로 바꾸지 않는다.
- 후속 divergence 분석은 두 결과를 이미 본 post-hoc exploratory 단계로 표시하고, committed aggregate의 same-row·
  direct/tool·source-native subgroup·band composition만 고정식으로 분해한다. Pooled effect·causal claim·새 winner는 금지한다.
- Fixed runner의 production build는 정확히 한 번 수행됐지만 최초 verify가 stored source mapping의 canonical key order와
  preregistered tuple order를 직접 비교해 fail-closed됐다. Result JSON/Markdown은 수정 없이 보존했고 metric을 해석하거나
  결과 주장을 수용하지 않았다. Verifier-only v2 계약은 mapping order만 비의미화하고 exact key/hash와 나머지 검증을
  보존하도록 사전등록했다. 그 계약을 소비하는 runner를 합성 상태 머신만으로 별도 commit한 뒤 clean `verify-input=start`에서
  corrected replay를 정확히 한 번 실행했다. Structural verify와 strict replay가 보존 JSON/Markdown을 재현했고 evidence
  `780967fa…`를 게시했다. ToolFailBench와 BFCL에서 accuracy·4:1 cost delta 부호가 서로 반대이므로 pooled effect, causal claim,
  significance claim 또는 새 threshold·prompt·policy·winner는 만들지 않는다.
- 논문의 exact vLLM/BF16/tensor-parallel Probe&Prefill reproduction을 완료했다고 주장하지 않는다.

관련 문서: [PAPER_REPRODUCTION.md](PAPER_REPRODUCTION.md), [ARCHITECTURE.md](ARCHITECTURE.md),
[OBSERVABILITY.md](OBSERVABILITY.md), [PORTFOLIO.md](PORTFOLIO.md).
