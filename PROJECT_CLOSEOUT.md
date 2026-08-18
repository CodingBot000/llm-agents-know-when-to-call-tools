# Project closeout

## 최종 상태

**`complete-with-declared-limitations`**

원래 reproduction roadmap과 포트폴리오 Definition of Done의 핵심 구현·검증을 완료했다. 선택 확장을 완료 조건으로 소급
승격하지 않으며, 아래 미수행 항목은 새 프로젝트/후속 연구로만 남긴다.

## Main 완료 항목

| 영역 | 상태 | 대표 증거 |
|---|---|---|
| Paper/reproduction 분석 | 완료 | `PAPER_REPRODUCTION.md`, official/local 차이 명시 |
| Dataset/model/hidden state | 완료 | fixed revisions, Qwen3-1.7B provenance, MPS materialization |
| Probe | 완료 | train-only fit, checkpoint, validation/official-test AUROC |
| Baselines/threshold | 완료 | native/prompt/probe 비교, 11-point sweep |
| Agent workflow | 완료 | LangGraph routing/fallback, bounded tool integration |
| Multi-step | 완료 | teacher-forced 450 chains + bounded live Calculator pilot |
| External validation | 완료 | ToolFailBench holdout과 failure analysis |
| Reliability | 완료 | risk-aware negative result, fallback/verifier 경계 |
| Eval harness | 완료 | immutable catalog v1 + additive v2 |
| Observability | 완료 | resource snapshot, private trace schema/runtime/adapter |
| Engineering | 완료 | tests, pinned Docker local build/run, configs/logging |
| Portfolio | 완료 | README, architecture, experiments, failure analysis, brief |
| Final-answer diagnostic | 완료 | Oracle tools 9, exact 0/3, strict format failure 3/3 |

## 최종 핵심 결과

- Official-test local probe AUROC `0.918069930256`, coverage `0.870666666667`
- Multi-step teacher-forced chain success `0.026666666667`
- ToolFailBench frozen probe accuracy `0.888425443170`
- Risk-aware는 ToolFailBench에서 probe보다 악화됐고 BFCL에서는 방향이 반대
- Bounded live Calculator: task `0/3`, completed steps `2/9`, actual tool correct `2/2`
- Oracle-route final answer: exact `0/3`, format failure `3/3`

마지막 두 결과는 tool 자체보다 routing survival과 downstream output protocol이 각각 독립 병목일 수 있음을 보여준다. N=3
calculator-only 진단이므로 일반화하지 않는다.

## Main과 Optional history 분류

- Main: History `001~119`, `143~149`, `162~168`
- Optional Extension: History `120~142`, `150~161`
- Failure/correction은 부모 작업의 분류를 상속

각 history 문서 상단과 `docs/README.md`에 분류를 표시했다.

## 선언된 제한사항 — 완료 blocker 아님

- Exact official vLLM/BF16/tensor-parallel six-model/three-seed reproduction
- CodeExecutor/Retriever live tool confirmation
- ToolFailBench 전체 final-answer benchmark
- Model-size/MLP 추가 ablation
- Hosted GitHub Actions 실제 성공 관찰과 multi-platform Docker publish
- External telemetry backend

이 항목들은 선택적 후속 연구다. 현재 프로젝트의 완료 상태를 바꾸지 않는다.

## 최종 검증 경계

- Portable explicit 41 modules / 265 tests
- Root unit 978 tests, intentional skip 2
- Root integration 235 tests, intentional skip 3
- Local Docker source commit build/runtime portable 164/164 each
- Integration proof와 live/final-answer result 모두 structural verify 및 strict replay PASS
- Git status clean at closeout commit
