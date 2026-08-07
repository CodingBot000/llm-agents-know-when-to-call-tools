# Agent Tool Reliability

LLM의 hidden state로 외부 도구가 필요한지를 예측하고, 그 판단을 실제 Agent routing에 적용해 신뢰성과 비용의 trade-off를 평가하는 연구 재현 프로젝트다.

## 현재 상태

**Phase 1-D 완료 — model-adaptive no-tool label protocol과 12-task MPS generation smoke 완료**

Phase 1-C의 고정 Qwen3-1.7B와 Phase 1-B의 12개 Calculator task를 연결해, tool schema는 보이지만 실행은 금지하는 local behavioral label protocol을 만들었다. 프로젝트가 독립 작성한 prompt·tool schema·strict parser, greedy generation, 최대 2 rounds를 hash로 고정하고 실제 MPS/FP16 generation을 수행했다. 최종 관찰은 `label 0` 6개, `label 1` 5개, 1,024-token length limit으로 판정하지 않은 `null` 1개다. Strict parser가 유효 tool-call로 분류한 round와 실제 tool 실행은 0개였다. 원본 instruction·gold answer·rendered prompt·token 배열·decoded output과 machine별 report는 Git에 넣지 않고, report SHA와 실행 계약만 작은 evidence manifest로 추적한다. 아직 hidden-state 추출, probe 학습 또는 paper 성능 재현은 수행하지 않았다.

## 연구 질문

> LLM이 답변을 생성하기 직전의 hidden state에는 외부 도구의 필요성을 구분할 수 있는 신호가 존재하는가?

원 논문은 이 신호가 linear probe로 해독된다고 보고하지만, 우리 프로젝트에서는 아직 확인하지 않았다. 이번 local smoke의 label은 객관적인 tool 필요성 ground truth가 아니라, **고정한 모델·prompt·backend·dtype·generation·parser 조건에서 tool 없이 직접 정답을 냈는가**라는 행동 관찰값이다. 다음 단계에서는 이 label protocol과 구분되는 neutral/current prompt로 hidden state를 추출하는 계약을 먼저 만든다. `null` 1개를 임의로 positive로 바꾸지 않으며, 12개 smoke를 paper probe 학습 데이터로 사용하지 않는다.

## 저장소 구조

```text
.
├── .python-version              # uv가 선택할 CPython patch version
├── uv.lock                     # 정확한 transitive dependency와 artifact hash
├── configs/                     # 재현 가능한 model·label·probe·평가 설정
├── data/
│   ├── manifests/               # source·선택 ID·hash metadata
│   ├── notices/                 # license 선언과 재배포 경계
│   ├── cache/                   # Hub source cache, Git 제외
│   └── processed/               # 선택된 실제 row, Git 제외
├── experiments/
│   ├── manifests/               # local report SHA·runtime·code evidence, Git 추적
│   └── local/                   # machine별 smoke report, Git 제외
├── models/                      # model provenance manifest와 license notice
├── scripts/
│   ├── diagnose_runtime.py      # Python/package/device/tensor 진단 CLI
│   ├── prepare_when2tool_dataset.py
│   ├── prepare_qwen3_model.py   # 고정 model 검증·tokenize·forward CLI
│   └── generate_qwen3_labels.py # local no-tool label authoring·generation·검증 CLI
├── src/
│   └── agent_tool_reliability/
│       ├── agent/               # routing, tool execution, workflow
│       ├── datasets/            # source 검증, strict decode, selection
│       ├── evaluation/          # label protocol, metrics, harness, failure analysis
│       ├── models/              # model loading·generation, hidden state, probe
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
HF_HUB_OFFLINE=1 uv run --locked --offline python scripts/generate_qwen3_labels.py tokenize --offline
HF_HUB_OFFLINE=1 uv run --locked --offline python scripts/generate_qwen3_labels.py generate --offline --all-selected --confirm-generation
HF_HUB_OFFLINE=1 uv run --locked --offline python scripts/generate_qwen3_labels.py verify --offline
```

2026-08-07~08에 관찰한 결과:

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
| Label 입력 계약 | Tool-visible initial prompt 12개, 입력당 379~421 tokens, 총 4,725 tokens |
| Local label protocol | Transformers/MPS FP16, greedy, task별 seed reset 17(greedy sampling에는 비활성), 최대 2 rounds, 최대 1,024 new tokens |
| Local label smoke | 0=6, 1=5, null=1(length limit), strict-valid tool-call round=0, tool execution=0, 총 2,227 generated tokens |
| Label evidence | protocol `074a0fee…`, report `45338dd8…`, tracked evidence `5c373466…` 검증 통과 |
| Tests | Unit 52개 + integration 10개 통과 |

Phase 1-A의 tensor smoke는 작은 tensor의 allocation과 덧셈만 확인했다. Phase 1-C에서는 Qwen3-1.7B의 짧은 입력 1개에 대한 전체 model forward를 확인했고, Phase 1-D에서는 최대 1,024 new tokens의 실제 generation을 확인했다. 그래도 긴 context 전반·모든 operator 조합·hidden state·학습·성능을 검증한 결과는 아니다. Label 실행 시간도 이 machine의 연결성 진단값이지 benchmark가 아니다.

공식 fixed code의 label path는 vLLM/BF16, tensor parallel 4, 최대 12 rounds와 round당 2,048 tokens를 사용한다. `hard_no_tool` 요청은 실제로 `no_tool` user policy가 되며 tool schema는 계속 보이고, tool call은 실행 전에 거부된다. 공개 runner는 model revision과 generation seed를 고정하지 않고 model의 sampling 설정을 상속한다. 또한 기본 no-reasoning detector와 관대한 parser/scorer를 사용한다. 이번 local protocol은 Transformers/MPS FP16, greedy, reasoning을 허용하는 독립 작성 prompt·schema·strict parser를 사용하므로 official reproduction이라고 부르지 않는다. Hard task `13001`은 1,024-token 상한에 도달했으며, 이 실패를 숨기거나 `label 1`로 바꾸지 않았다.

Tracked evidence manifest는 생성과 같은 process에서 report bytes, model·dataset·protocol, 실행에 관여한 project source, `uv.lock`, Python/package/MPS 정보를 함께 hash로 고정한다. Offline verify는 이 digest와 report의 schema·state 전이를 다시 검사한다. 다만 raw output을 보존하지 않으므로 숫자 정답을 다시 parse·채점하거나 2번째 round의 prompt lineage를 재생하지는 못한다. 또한 length-limit은 내용을 parse하기 전에 종료 판정하므로 “strict-valid tool-call round 0”이 그 잘린 출력 안에 tool marker도 전혀 없었다는 뜻은 아니다. 즉 “구조 검증 + 생성 시점 digest anchor”이지 raw trace 재현은 아니다.

Dataset card는 `license: mit`를 선언하지만 고정 tree에는 standalone `LICENSE`와 완전한 copyright notice가 없다. 따라서 실제 upstream row는 계속 Git에서 제외하며, 재배포가 필요해지면 license notice를 다시 확인한다. Fixed reference code snapshot에서도 확인 가능한 `LICENSE`/`NOTICE`를 찾지 못했으므로 upstream prompt·parser·tool schema·source를 복사하지 않고 behavioral specification으로만 관찰했다. Model repository는 고정 revision의 완전한 Apache-2.0 `LICENSE`를 별도로 검증했지만, model file도 local cache에만 둔다. Dataset Viewer나 mutable `main`은 탐색용으로만 사용하고, 재현 경로는 full SHA와 local byte hash를 검증한다.

## 결과에 관한 주의

12개 local behavioral label은 연결성 smoke의 관찰 결과일 뿐 논문의 accuracy, probe 성능, tool-call 감소율, latency 또는 비용을 재현한 결과가 아니다. 특히 `label 1`은 이 protocol에서 direct answer가 틀렸다는 뜻이지, tool을 실행하면 반드시 맞는다는 뜻이 아니다. 그런 성능 수치는 별도 평가 실험이 끝난 뒤에만 기록한다.
