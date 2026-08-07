# Agent Tool Reliability

LLM의 hidden state로 외부 도구가 필요한지를 예측하고, 그 판단을 실제 Agent routing에 적용해 신뢰성과 비용의 trade-off를 평가하는 연구 재현 프로젝트다.

## 현재 상태

**초기 준비 / 첫 실행 Step 1 — 저장소 골격 구성 완료, Phase 0 미착수**

현재는 코드가 들어갈 위치와 최소 패키지 경계만 만들었다. 아직 논문 분석, 데이터 다운로드, 모델 실행, probe 학습 또는 성능 실험을 수행하지 않았다.

## 연구 질문

> LLM이 답변을 생성하기 직전의 hidden state에는 외부 도구의 필요성을 구분할 수 있는 신호가 존재하는가?

이 질문과 실험 범위는 다음 단계의 논문 및 공식 구현 분석을 통해 검증하고 구체화한다.

## 저장소 구조

```text
.
├── configs/                     # 재현 가능한 모델·probe·평가 설정
├── data/                        # 로컬 데이터셋과 데이터 관리 정책
├── experiments/                 # 실험 결과와 비교 보고서
├── scripts/                     # 사람이 실행하는 얇은 CLI 진입점
├── src/
│   └── agent_tool_reliability/
│       ├── agent/               # routing, tool execution, workflow
│       ├── evaluation/          # metrics, harness, failure analysis
│       ├── models/              # model loading, hidden state, probe
│       └── utils/               # config, seed, logging 등 공통 기능
└── tests/
    ├── unit/                    # 작은 단위의 독립 테스트
    └── integration/             # 여러 컴포넌트를 연결한 테스트
```

계획서의 `src/models`, `src/agent` 같은 최상위 모듈 대신 `src/agent_tool_reliability/`라는 하나의 package namespace 아래에 배치했다. 설치했을 때 다른 프로젝트의 `models`, `utils` 패키지와 이름이 충돌할 가능성을 줄이기 위한 구조다.

## 현재 검증 방법

아직 외부 dependency를 설치하지 않았으므로 표준 라이브러리의 `unittest`만 사용한다.

```bash
PYTHONPATH=src python3 -m unittest discover -s tests/unit -v
```

이 명령은 source package와 책임별 namespace를 import할 수 있는지만 확인한다. `pyproject.toml`을 이용한 build와 install은 아직 검증하지 않았다.

현재 로컬 검증에는 Python 3.14.6을 사용했다. `pyproject.toml`의 Python 3.11 이상 표기는 계획서에 따른 지원 목표이며, 실제 ML dependency 호환 버전과 dependency pinning은 논문 및 공식 구현을 분석한 뒤 Phase 1에서 확정한다.

## 결과에 관한 주의

아직 측정된 연구 결과가 없다. 성능, tool call 감소율, latency 또는 비용에 관한 수치는 실제 실험이 끝난 뒤에만 기록한다.
