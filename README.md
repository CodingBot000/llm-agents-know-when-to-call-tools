# Agent Tool Reliability

LLM의 hidden state로 외부 도구가 필요한지를 예측하고, 그 판단을 실제 Agent routing에 적용해 신뢰성과 비용의 trade-off를 평가하는 연구 재현 프로젝트다.

## 현재 상태

**Phase 1-C 완료 — 고정 Qwen3-1.7B artifact, tokenizer 계약과 MPS full-model forward smoke 완료**

Phase 1-B의 고정 When2Tool 12개 입력에 이어 `Qwen/Qwen3-1.7B`도 full revision SHA로 고정했다. Hub metadata와 12개 artifact의 크기·hash·Safetensors 구조·license를 먼저 검사한 뒤, local cache만 사용하는 경로에서 12개 입력을 tokenize하고 그중 1개를 실제 MPS/FP16 전체 모델 forward로 통과시켰다. 원본 model·tokenizer file, prompt, token ID, logits와 machine별 보고서는 Git에 넣지 않는다. 아직 tool/no-tool label 생성, hidden-state 추출, probe 학습 또는 성능 재현 실험은 수행하지 않았다.

## 연구 질문

> LLM이 답변을 생성하기 직전의 hidden state에는 외부 도구의 필요성을 구분할 수 있는 신호가 존재하는가?

원 논문은 이 신호가 linear probe로 해독된다고 보고하지만, 우리 프로젝트에서는 아직 확인하지 않았다. Dataset과 model 입력 경로의 연결만 검증됐으며, 다음 단계에서는 label을 어떤 prompt·backend·판정 규칙으로 만들지 먼저 고정한다. Hidden-state extraction은 label 규약과 분리해 그 다음 단계에서 진행한다.

## 저장소 구조

```text
.
├── .python-version              # uv가 선택할 CPython patch version
├── uv.lock                     # 정확한 transitive dependency와 artifact hash
├── configs/                     # 재현 가능한 model smoke·probe·평가 설정
├── data/
│   ├── manifests/               # source·선택 ID·hash metadata
│   ├── notices/                 # license 선언과 재배포 경계
│   ├── cache/                   # Hub source cache, Git 제외
│   └── processed/               # 선택된 실제 row, Git 제외
├── experiments/
│   └── local/                   # machine별 smoke report, Git 제외
├── models/                      # model provenance manifest와 license notice
├── scripts/
│   ├── diagnose_runtime.py      # Python/package/device/tensor 진단 CLI
│   ├── prepare_when2tool_dataset.py
│   └── prepare_qwen3_model.py   # 고정 model 검증·tokenize·forward CLI
├── src/
│   └── agent_tool_reliability/
│       ├── agent/               # routing, tool execution, workflow
│       ├── datasets/            # source 검증, strict decode, selection
│       ├── evaluation/          # metrics, harness, failure analysis
│       ├── models/              # model loading, hidden state, probe
│       └── utils/
│           └── runtime.py       # MPS/CPU와 dtype 선택 정책
└── tests/
    ├── unit/                    # 작은 단위의 독립 테스트
    └── integration/             # 여러 컴포넌트를 연결한 테스트
```

계획서의 `src/models`, `src/agent` 같은 최상위 모듈 대신 `src/agent_tool_reliability/`라는 하나의 package namespace 아래에 배치했다. 설치했을 때 다른 프로젝트의 `models`, `utils` 패키지와 이름이 충돌할 가능성을 줄이기 위한 구조다.

## 환경 재현

`uv`는 `.python-version`을 읽어 Python 3.11.15를 선택하고, `uv.lock`에 기록된 정확한 dependency로 `.venv`를 만든다.

```bash
uv sync --locked
```

| 파일 | 역할 |
|---|---|
| `.python-version` | Python `3.11.15` version request |
| `pyproject.toml` | 직접 사용하는 package와 허용 Python 범위 선언 |
| `uv.lock` | 해결된 runtime/data dependency, platform별 wheel과 hash 고정 |
| `.venv/` | 실제 설치 환경. Local artifact이므로 Git에서 제외 |

`uv.lock`은 여러 platform의 조건을 담는 universal lock이다. 그러나 이번에 실제 설치하고 실행한 환경은 **macOS arm64 한 대뿐**이다. Linux/CUDA 호환성은 아직 측정하지 않았다.

## 현재 검증 방법

```bash
uv lock --check
uv sync --check
uv pip check
uv run --locked python -m unittest discover -s tests/unit -v
uv run --locked python -m unittest discover -s tests/integration -v
uv run --locked python scripts/diagnose_runtime.py
uv run --locked python scripts/prepare_when2tool_dataset.py download
uv run --locked python scripts/prepare_when2tool_dataset.py prepare --offline
uv run --locked python scripts/prepare_when2tool_dataset.py verify --offline
uv run --locked python scripts/prepare_qwen3_model.py inspect
uv run --locked python scripts/prepare_qwen3_model.py download
uv run --locked --offline python scripts/prepare_qwen3_model.py tokenize --offline
HF_HUB_OFFLINE=1 uv run --locked --offline python scripts/prepare_qwen3_model.py forward --offline
HF_HUB_OFFLINE=1 uv run --locked --offline python scripts/prepare_qwen3_model.py verify --offline
```

2026-08-07에 관찰한 결과:

아래의 Safetensors round-trip과 native extension architecture는 별도 수동 점검 결과다. 정확한 명령과 출력은 `docs/history/005_2026-08-07_runtime_environment.md`에 기록한다.

| 항목 | 결과 |
|---|---|
| Python | `3.11.15`, target 일치 |
| NumPy | `2.2.6` import 성공 |
| Safetensors | `0.5.3` import 및 임시 file round-trip 성공 |
| PyTorch | `2.6.0`, MPS built/available 모두 `true` |
| Transformers | `4.55.2` import 성공 |
| Native extension | PyTorch·Safetensors·Tokenizers 모두 `arm64` 확인 |
| Runtime 선택 | `mps` + `float16` |
| Tensor smoke | `mps:0` FP16 연산 성공 |
| Dataset source | `cesun/When2Tool@4a6d05f...`, card와 train shard hash 일치 |
| Dataset schema | 900 rows, 10 columns, null 0, JSON-string 4개 strict decode |
| Calculator 선택 | 60개 중 easy/medium/hard 각 4개, 총 12개 |
| Semantic selection hash | `d9f4aeed10c86a635c4c978ce424187851126c2e70da6eb1c8b7254d5d0fab93` |
| Model source | `Qwen/Qwen3-1.7B@70d244cc...`, 12개 file과 고정 Apache-2.0 license 검증 |
| Model artifact | 총 `4,079,450,110` bytes, Safetensors tensor 311개와 BF16 metadata 검증 |
| Tokenizer 계약 | 선택 입력 12개, 입력당 23~65 tokens, 총 453 tokens |
| Forward smoke | `mps:0` FP16, 입력 `(1, 24)`, finite logits `(1, 1, 151936)` |
| Runtime model | tied weight 반영 parameter `1,720,574,976`개, tensor footprint `3,441,150,208` bytes (FP16 parameters + 256-byte FP32 buffer) |
| Tests | Unit 27개 + integration 9개 통과 |

Phase 1-A의 tensor smoke는 작은 tensor의 allocation과 덧셈만 확인했다. Phase 1-C에서는 Qwen3-1.7B의 짧은 입력 1개에 대한 전체 model forward까지 확인했지만, generation·긴 context·모든 operator 조합·hidden state·학습·성능을 검증한 결과는 아니다. 측정한 시간과 memory도 이 machine의 연결성 진단값이지 benchmark가 아니다.

Dataset card는 `license: mit`를 선언하지만 고정 tree에는 standalone `LICENSE`와 완전한 copyright notice가 없다. 따라서 실제 upstream row는 계속 Git에서 제외하며, 재배포가 필요해지면 license notice를 다시 확인한다. Model repository는 고정 revision의 완전한 Apache-2.0 `LICENSE`를 별도로 검증했지만, model file도 local cache에만 둔다. Dataset Viewer나 mutable `main`은 탐색용으로만 사용하고, 재현 경로는 full SHA와 local byte hash를 검증한다.

## 결과에 관한 주의

아직 측정된 연구 결과가 없다. 성능, tool call 감소율, latency 또는 비용에 관한 수치는 실제 실험이 끝난 뒤에만 기록한다.
