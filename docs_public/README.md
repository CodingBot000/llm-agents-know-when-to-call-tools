# Public documentation

이 디렉터리는 **LLM Agents Already Know When to Call Tools — Even Without Reasoning**의 핵심 가설을 독립적으로 재현하고,
hidden-state 기반 tool routing의 신뢰성을 분석한 프로젝트의 공개용 문서다.

내부 `docs/`에 보존된 168개 작업 기록을 그대로 공개하지 않고, 연구 질문·방법·결과·실패·재현성만 외부 검토에 적합하게
재구성했다. Raw dataset row, prompt/output, hidden tensor, per-row probability와 local trace는 포함하지 않는다.

## 핵심 질문

> LLM은 응답을 생성하기 전에 외부 tool이 필요한지 내부적으로 구분할 수 있는가? 그 신호를 lightweight probe로 읽어 실제
> Agent routing에 적용하면 정확도·tool usage·비용·신뢰성은 어떻게 달라지는가?

## 프로젝트 상태

**`complete-with-declared-limitations`**

핵심 reproduction, probe, routing baseline, threshold 분석, LangGraph workflow, multi-step 평가, external validation,
failure analysis, observability, Docker와 final diagnostic을 완료했다. Exact official six-model grid와 일부 확장은 명시적
제한사항으로 남긴다.

## 추천 읽기 순서

1. [Research and scope](RESEARCH_AND_SCOPE.md)
2. [System design](SYSTEM_DESIGN.md)
3. [Experiments and results](EXPERIMENTS_AND_RESULTS.md)
4. [Failure analysis](FAILURE_ANALYSIS.md)
5. [Reproducibility](REPRODUCIBILITY.md)
6. [Privacy and artifacts](PRIVACY_AND_ARTIFACTS.md)
7. [Limitations](LIMITATIONS.md)

진행 과정:

- [Main timeline](history/MAIN_TIMELINE.md)
- [Optional extensions](history/OPTIONAL_EXTENSIONS.md)
- [Failures and corrections](history/FAILURES_AND_CORRECTIONS.md)
- [Documentation curation history](history/DOCUMENTATION_CURATION.md)

## 대표 결과

| Evaluation | Result | Interpretation |
|---|---:|---|
| Independent local official-test protocol | AUROC `0.918069930256` | Binary-valid 1,959 rows; exact official reproduction은 아님 |
| Multi-step transfer | Chain success `0.026666666667` | Single-hop representation이 observation-bearing states에 약함 |
| ToolFailBench holdout | Frozen probe accuracy `0.888425443170` | 959-row routing-only holdout |
| Risk-aware extension | Accuracy `0.812304483837` | Frozen probe보다 악화된 사전등록 extension |
| Bounded live Calculator | Task `0/3`, tool correct `2/2` | Tool보다 routing survival이 병목 |
| Oracle final-answer diagnostic | Exact `0/3`, format failure `3/3` | Routing 제거 후에도 output protocol 병목 존재 |

서로 다른 population과 scientific role의 결과를 하나의 leaderboard로 합치지 않는다.

## 빠른 검증

```bash
uv sync --locked
uv run --locked --offline python scripts/check.py portable --offline
```

Portable boundary는 raw/local artifact 없이 committed source와 evidence를 검증한다. 전체 numerical reproduction에는 별도로 고정된
dataset/model acquisition과 local-only artifact가 필요하다.

## 관련 진입점

- [Project README](../README.md)
- [Project closeout](../PROJECT_CLOSEOUT.md)
- [Paper reproduction notes](../PAPER_REPRODUCTION.md)
- [Experiment catalog](../experiments/evaluation/catalog.v2.md)
