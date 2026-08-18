# Agent Tool Reliability — portfolio brief

## 프로젝트 요약

Qwen3-1.7B가 외부 도구의 필요성을 hidden representation에 얼마나 담고 있는지 측정하고, 그 신호를 실제 routing decision으로
옮길 때 어디서 신뢰성이 깨지는지 분석한 독립 재현·확장 프로젝트다. 단일 좋은 숫자보다 **누수 방지, 실패 보존, 독립 test,
부정적 결과 공개, 재현 가능한 evidence flow**를 우선했다.

## 내가 구축한 것

- When2Tool fixed-revision ingestion과 model-specific no-tool label protocol
- 29개 layer × 2,048 hidden dimension의 all-layer feature materialization
- Train 602행에만 fit한 scaler와 six-C L2 logistic-regression selection
- 2,250 assigned official-test one-shot evaluation과 null/coverage 처리
- Native/prompt/probe paired validation, threshold trade-off, LangGraph routing replay
- 450 three-step chain에 대한 teacher-forced multi-step transfer evaluation
- ToolFailBench 40-row pilot와 unseen 959-row risk-aware holdout
- Raw-free failure analysis, immutable 9-source catalog v1 + BFCL을 포함한 10-source catalog v2
- Middle/last single-layer validation ablation과 corrected verifier-only recovery
- Durable marker/no-clobber/no-retry artifact transactions
- RSS/VSZ/peak memory observability와 265-test clean-export portable CI·local Docker boundary
- Agent event→trace 변환을 별도 preregistered adapter contract로 분리
- Workflow를 import하지 않는 deterministic trace adapter와 private-store synthetic integration
- Isolated LangGraph integration proof runner: marker/no-retry, pure tool, adapter/store, strict replay synthetic 14/14
- Integration proof one-shot: direct/tool/abstain exact 1/2/1, private trace 3개, structural + strict replay PASS
- Calculator live runner synthetic 12/12: frozen route, safe AST tool, terminal skip, trace, fixed denominator, strict replay

## 대표 결과

| Result | Value | Meaning |
|---|---:|---|
| Official-test probe AUROC | `0.918069930256` | 독립 local protocol의 binary-valid 1,959행 |
| Official-test accuracy | `0.842266462481` | threshold 0.5, null 제외 binary-valid denominator |
| Official-test coverage | `0.870666666667` | 2,250 assigned 중 binary-valid 비율 |
| Three-router common validation BA | probe `0.861`, prompt `0.677`, native `0.511` | 103 same-row common denominator, validation |
| Multi-step step recall / chain success | `0.281481481481 / 0.026666666667` | single-hop representation의 transfer 실패 |
| ToolFailBench holdout probe accuracy | `0.888425443170` | 959-row fixed holdout routing |
| Risk-aware extension accuracy | `0.812304483837` | probe보다 나쁜 사전등록 extension |
| BFCL risk-aware / probe / prompt accuracy | `0.716075156576 / 0.549060542797 / 0.847599164927` | 479-row routing-only cross-benchmark confirmation |
| Risk-aware−probe cross-benchmark Δ | TFB accuracy/cost `-0.076120959333 / +0.382690302398`; BFCL `+0.167014613779 / -0.298538622129` | 효과 방향이 population에 따라 반대인 post-hoc descriptive result |
| Single-layer validation AUROC | middle-14 `0.892888370737`, last-28 `0.811570970563` | all-layer 대비 각각 `-0.038181288254`, `-0.119498688429`; validation-only/no winner |
| Calculator live multi-step pilot | task `0/3`, completed steps `2/9`, actual tool correct `2/2` | Frozen routing이 step 1/2에서 terminal skip; calculator-only N=3/no generalization |
| Oracle final-answer diagnostic | exact `0/3`, format failure `3/3` | Oracle tools 9회 뒤 strict output protocol 실패; routing 외 downstream format 병목, N=3 |

## 가장 중요한 엔지니어링 판단

### 1. 실패를 지우지 않았다

NumPy 2.2.6/M4 warning, HTTP/Xet access warning, ID-domain mismatch, runtime-schema validator 오류가 생길 때 marker를 지우고 재실행하지
않았다. 실패 evidence → 별도 diagnostic/correction contract → 새 namespace 순서를 유지했다. 이 때문에 Git history는 길지만,
“최초 실행”과 “수정 뒤 실행”을 구분할 수 있다.

### 2. 결과를 본 뒤 규칙을 바꾸지 않았다

Split, feature layout, C grid, q12 tie-break, threshold 0.5, null policy, holdout policy를 수치 전에 고정했다. Risk-aware extension이
probe보다 나빴지만 threshold와 prompt를 holdout에 맞춰 다시 고르지 않았다.

### 3. 비교 가능한 것만 비교했다

Validation 167, official-test 1,959 binary-valid, Counting 55, multi-step 1,350 state, ToolFailBench 959의 분모와 과학적 지위가
다르다. Unified catalog는 이들을 같은 schema로 표시하지만 하나의 winner ranking으로 합치지 않는다.

### 4. 메모리 숫자의 의미를 분리했다

64GiB Mac의 짧은 Python process에서도 VSZ 약 446GB, RSS 약 20MB가 동시에 관찰됐다. 따라서 과거 Activity Monitor 99GB를
resident RAM으로 단정하지 않고 다음 run부터 RSS/VSZ/peak/physical counters를 별도로 남기게 했다.

### 5. 외부 결과의 방향이 달라도 숨기지 않았다

ToolFailBench에서 risk-aware는 probe보다 나빴지만 BFCL에서는 probe보다 나았다. 반면 BFCL의 fixed prompt router는
risk-aware보다 좋았다. 이 차이를 한 benchmark의 winner로 통합하지 않고 population dependence와 routing-only 경계를
그대로 catalog v2에 보존했다.

### 6. 결과 파일이 생성돼도 verifier가 끝나기 전에는 결과로 채택하지 않았다

사전등록된 cross-benchmark decomposition을 한 번 실행한 뒤 최초 verifier가 provenance mapping 순서 비교에서 중단됐다.
출력 두 파일을 재실행·덮어쓰기·해석하지 않고 exact hash로 보존했으며, 원인과 재시도 금지 경계를 raw-free failure evidence로
남겼다. 이어서 mapping order만 교정하고 key/hash·Git provenance·산술·renderer는 유지하는 v2 계약을 corrected replay 전에
사전등록했다. 그 계약의 fixed four-command runner도 보존 production result을 replay하기 전에 합성 입력으로 먼저
고정했다. Clean runner commit에서 corrected replay를 한 번 실행해 exact key/hash·Git provenance·기존 산술·renderer를
통과했고, structural verify와 strict replay까지 같은 보존 result을 재현했다. 계산 완료와 검증 완료를 서로 다른 상태로
다루는 재현성 원칙을 실제 실패와 회복 모두에 적용했다.

## 실패에서 얻은 연구 결론

- Linear decodability가 곧 robust multi-step reasoning은 아니다.
- Prompt secondary check가 항상 risk를 줄이지 않는다. 이 실험에서는 probe-correct 121행을 잃고 48행만 복구했다.
- Hard routing accuracy와 end-to-end tool execution quality는 다른 문제다.
- Null/coverage를 숨기면 accuracy가 과장될 수 있다.
- Reproducibility는 seed 하나보다 source revision, prompt, parser, runtime, artifact lifecycle 전체 계약에 달려 있다.

## 검증 규모와 한계

- Local full suite: unit `978` (probe-stack isolation skip `2`), integration `235` (intentional skip `3`)
- Locked `environments/probe_v2` targeted suite: Phase 12 original runner `13/13`, recovery runner `13/13` PASS
- Clean source export: portable `265` tests, integration/live/final-answer V2 runner 및 Docker 검증 포함
- Local Docker: corrected context `8.58 MB`, build-time/runtime network-none portable 각각 `164/164` PASS,
  `linux/arm64` image digest `sha256:04d8d91d…`
- GitHub Actions: workflow configured, hosted success는 아직 미측정
- Exact official paper reproduction은 아님: Apple MPS/FP16 independent protocol이며 official vLLM/BF16/tensor-parallel grid를 실행하지 않음
- Phase 12 single-layer ablation production one-shot은 1회 실행됐으나 post-publish verifier의 Git SHA-1/SHA-256 길이 혼동으로
  evidence 전 fail-closed됨. Final bundle을 수정하지 않은 hash-algorithm-only recovery v2를 별도 계약·runner로 실행했고,
  corrected structural verify와 no-fit strict replay가 PASS함. 결과는 validation-only이며 새 winner/policy를 만들지 않음
- Hosted Docker/CI 관찰, live multi-step tool execution, final-answer ToolFailBench evaluation은 남아 있음
- Phase 13 trace schema/privacy/runtime와 synthetic adapter 구현은 완료했으며 workflow-specific binding·production trace 관찰은 남아 있음
- 과거 Counting replay에는 runtime event field가 없어 trace를 소급 합성하지 않으며, 새 bounded run contract가 필요함
- Bounded live Calculator pilot은 완료했으나 N=3이며 final-answer generation과 cross-environment confirmation은 남아 있음

## 빠른 검토 순서

1. [EXPERIMENTS.md](EXPERIMENTS.md) — 숫자와 해석 경계
2. [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md) — 부정적 결과의 mechanism
3. [ARCHITECTURE.md](ARCHITECTURE.md) — pipeline과 durable artifact 설계
4. [PAPER_REPRODUCTION.md](PAPER_REPRODUCTION.md) — 논문과 독립 구현의 차이
5. [OBSERVABILITY.md](OBSERVABILITY.md) — memory와 CI 경계
6. [Unified catalog v2](experiments/evaluation/catalog.v2.md) — canonical 10-source normalized inventory
