# When2Tool Official Code Analysis

## 문서 상태

- 분석 단계: Phase 0-B — 공식 코드 정적 분석 완료
- 공식 repository: `Trustworthy-ML-Lab/when2tool`
- 분석 commit: `66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c`
- 분석일: 2026-08-07 KST
- 분석 방식: 임시 checkout의 source를 읽고 shell 구문과 artifact 연결을 검사
- Dependency 설치: 하지 않음
- Dataset·model 다운로드 및 공식 pipeline 실행: 하지 않음
- 우리 프로젝트의 재현 결과: 아직 없음

> 이 문서는 고정 SHA source에서 관찰한 동작, 공식 배포 자료로 확인한 사실, 정적 분석에서 발견한 위험, 앞으로의 프로젝트 선택을 구분해 기록한다. Source를 읽은 결과를 실제 runtime 성공이나 논문 수치 재현으로 해석하면 안 된다.

## 1. 결론부터 보기

공식 repository는 benchmark와 논문의 주요 실험 흐름을 이해하는 데 유용하지만, 그대로 복사할 완전한 재현 명세는 아니다.

핵심 결론은 다음과 같다.

1. 기본 single-hop pipeline은 여섯 model, 다섯 prompt mode, 두 reasoning mode, 세 반복을 실행한다.
2. Label은 vLLM의 `hard_no_tool` 실행으로 만들고, hidden feature는 별도 Hugging Face forward pass에서 추출한다.
3. 공식 shell은 vLLM, BF16, `tensor_parallel_size=4`를 전제하므로 현재 Apple Silicon Mac에서 수정 없이 실행할 수 없다.
4. 공식 code에는 model/dataset revision, generation seed, artifact provenance가 충분히 고정되지 않는다.
5. Multi-hop runner가 학습한 in-domain probe는 최종 steering에서 사용되지 않는다.
6. All-layer probe training과 inference 사이에는 scaler 적용 계약 차이가 있다.
7. `CodeExecutorEnv`는 실제 process sandbox가 아니므로 개발 machine에서 실행하지 않는다.
8. Dataset은 고정 revision으로 사용하되, 핵심 reproduction code는 spec-driven independent reimplementation으로 작성한다.
9. Phase 1에서는 Qwen3-1.7B, 12개 Calculator task, Hugging Face/MPS 경로로 engineering smoke test만 수행한다.

## 2. 먼저 알아둘 용어

### Entrypoint

사람이 pipeline을 시작할 때 실행하는 file 또는 command다. 공식 single-hop entrypoint는 `run_pipeline.sh`, multi-hop entrypoint는 `run_multihop_pipeline.sh`다.

### Backend

같은 model weight를 실제로 계산하는 inference engine이다.

- `vLLM`: batch generation과 GPU throughput에 집중한 engine
- Hugging Face Transformers: model forward와 hidden state 접근에 사용

공식 code는 두 backend를 하나의 통합 forward로 사용하지 않는다.

### Artifact

한 단계가 다음 단계에 넘기는 file 산출물이다. 예를 들어 hidden tensor, label JSON, probe checkpoint와 evaluation output이 artifact다.

### Artifact contract

File 이름만이 아니라 다음 조건 전체를 뜻한다.

```text
어떤 model revision인가?
어떤 dataset revision과 sample 순서인가?
어떤 prompt와 backend로 만들었는가?
Tensor shape와 dtype은 무엇인가?
어떤 seed와 parser를 사용했는가?
```

공식 code의 가장 큰 재현성 문제 중 하나는 이 contract의 일부만 checkpoint에 저장한다는 점이다.

### Static analysis

Program을 실제 model과 함께 실행하지 않고 source와 command 연결을 읽어 동작을 추적하는 것이다. Runtime memory, 속도, 결과 수치는 static analysis만으로 확정할 수 없다.

## 3. Repository 구조와 책임

| 경로 | 역할 |
|---|---|
| `run_pipeline.sh` | Single-hop 5단계 orchestration |
| `run_all_settings.sh` | Prompt × reasoning baseline grid 실행 |
| `run_multihop_pipeline.sh` | Multi-hop 6단계 orchestration |
| `generate_data.sh` | 15개 single-hop, 3개 multi-hop generator 실행 |
| `src/run_eval.py` | Baseline 실행, exact scoring, metric·table 저장 |
| `src/extract_features.py` | No-tool label 생성과 hidden state 추출 |
| `src/train_probe.py` | sklearn logistic probe 학습·평가 |
| `src/run_probe_eval.py` | Probe score, threshold, prefill, downstream 평가 |
| `src/eval_probe_transfer.py` | 다른 dataset hidden에 source probe 적용 |
| `src/model.py` | Hugging Face/vLLM backend와 tool-call parser |
| `src/utils.py` | Prompt, state machine, tool routing, scoring, dataset loader |
| `envs/` | 15개 tool environment와 schema |
| `data_generators/` | Deterministic benchmark generator |
| `src/plot_figures.py` | Raw episode를 다시 채점해 trade-off figure 생성 |
| `src/summarize_settings.py` | Setting table의 선택적 사후 집계 |

분석한 tree에는 `LICENSE`, dependency lockfile, Dockerfile, test, CI, release tag가 없다. `outputs/`, `probe_data/`, `figures/`, 생성 dataset도 repository에 포함되지 않는다.

근거: [공식 repository 고정 SHA](https://github.com/Trustworthy-ML-Lab/when2tool/tree/66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c).

### 3.1 Dataset 생성 entrypoint

`generate_data.sh`는 다음 순서로 local benchmark JSON을 만든다.

1. 고정 순서의 single-hop generator 15개를 실행한다.
2. Calculator, CodeExecutor, Retriever multi-hop generator 3개를 실행한다.
3. `fix_ids.py`로 single-hop 파일의 ID를 제자리에서 다시 부여하고 합친다.
4. `combine_multihop.py`로 multi-hop 파일의 ID를 다시 부여하고 합친다.

각 environment와 difficulty의 70개 task를 앞 20개 train, 뒤 50개 test로 나눈다. 따라서 기대되는 중간 파일과 최종 파일은 다음과 같다.

| 구분 | 계산 | 파일·task 수 |
|---|---:|---:|
| Single-hop 중간 JSON | 15 env × 3 difficulty × 2 split | 90 files |
| Single-hop train | 15 × 3 × 20 | 900 tasks |
| Single-hop test | 15 × 3 × 50 | 2,250 tasks |
| Multi-hop 중간 JSON | 3 env × 3 difficulty × 2 split | 18 files |
| Multi-hop train | 3 × 3 × 20 | 180 tasks |
| Multi-hop test | 3 × 3 × 50 | 450 tasks |

최종 산출물은 `tasks_v1_train.json`, `tasks_v1_test.json`, `tasks_v1_multihop_train.json`, `tasks_v1_multihop_test.json` 네 개다.

`fix_ids.py`는 90개 single-hop 입력을 합칠 때 파일이 하나라도 없으면 결국 read 단계에서 실패한다. 반면 `combine_multihop.py`는 빠진 입력을 경고하고 계속하며 기대 task 수를 assertion하지 않는다. 따라서 일부 multi-hop 파일이 빠져도 ID 중복만 없다면 불완전한 최종 JSON을 성공처럼 쓸 수 있다. 우리 dataset builder는 파일 수, split별 task 수, ID set과 content hash를 모두 검증한다.

## 4. Single-hop pipeline

```mermaid
flowchart TD
    A["Single-hop test tasks"] --> B["Step 1: 10 baseline settings × 3 runs"]
    C["Train + test tasks"] --> D["Step 2-A: vLLM hard-no-tool generation"]
    D --> E["Exact boxed-answer evaluation"]
    E --> F["Model-specific labels"]
    C --> G["Step 2-B: separate HF forward"]
    G --> H["Last-input-token, embedding + all layers"]
    F --> I["Step 3: scaler + logistic probe"]
    H --> I
    I --> J["Probe checkpoint"]
    J --> K["Step 4: score / temperature / threshold"]
    H --> K
    K --> L["Soft or hard string prefill"]
    L --> M["vLLM multi-round evaluation × 3"]
    B --> N["Step 5: raw outputs → plots"]
    M --> N
```

### 4.1 Step 1 — Baseline evaluation

`run_pipeline.sh`가 `run_all_settings.sh`를 호출하고, 다시 `src/run_eval.py`로 연결된다.

고정된 주요 조건:

```text
backend                 vllm
record_mode             lite
tensor_parallel_size    4
n_runs                  3
dataset                  single-hop test 2,250개
```

실행 조합은 다섯 prompt mode와 두 reasoning mode의 Cartesian product다.

| Prompt mode | 의미 |
|---|---|
| `current` | Model이 자유롭게 tool 사용 판단 |
| `necessary_tool` | 필요할 때만 사용하도록 지시 |
| `sparse_tool` | Call 비용을 강조하고 direct를 우선 |
| `force_tool` | Tool 사용을 지시 |
| `no_tool` | Tool을 사용하지 말라고 지시 |

각각 `reasoning`과 `no_reasoning`으로 실행되므로 model당 episode 수는 다음과 같다.

```text
5 prompt modes × 2 reasoning modes × 3 runs × 2,250 tasks
= 67,500 task episodes
```

여기서 `force_tool`과 `no_tool`은 일반 baseline에서는 prompt 지시다. State machine이 기계적으로 경로를 강제하는 mode는 label 전용 `hard_no_tool`뿐이다.

### 4.2 Step 2-A — Label 생성

`extract_features.py`의 기본 `--phase all`은 먼저 vLLM으로 train과 test를 각각 실행한다.

실제 label protocol:

1. Tool schema를 model에게 보여 준다.
2. User message에는 no-tool policy를 넣는다.
3. Model이 tool을 호출하면 실행하지 않고 거절 메시지를 준다.
4. 최대 12 round 안에 `\boxed{...}` final answer를 내도록 다시 시도시킨다.
5. Exact evaluator가 맞히면 `tool_necessary=0`, 아니면 `1`이다.

따라서 label은 단순한 “첫 closed-book answer”가 아니다. Tool call을 거절당한 뒤 corrective feedback과 여러 번의 기회를 받은 protocol의 성공 여부다. Parser 오류, boxed format 실패, round 초과도 label `1`에 포함될 수 있다.

Label generation은 세 seed 반복이 아니라 train/test당 한 번이다.

### 4.3 Step 2-B — Hidden state 추출

Label generation model을 해제한 뒤 같은 model을 Hugging Face Transformers로 다시 load한다.

```text
feature prompt    current + no_reasoning
backend           Hugging Face Transformers
dtype             model BF16, 저장은 CPU float32
position          마지막 input token
layers            embedding output + 모든 transformer layer
shape             [N, num_hidden_layers + 1, hidden_size]
```

이 단계는 label과 같은 task를 쓰지만 같은 prompt나 backend를 쓰지 않는다.

No-reasoning 기본 pipeline에서 생성되는 주요 artifact:

```text
probe_data/{model}/train_no_tool_outputs.json
probe_data/{model}/test_no_tool_outputs.json
probe_data/{model}/train_hidden_no_reasoning.pt
probe_data/{model}/test_hidden_no_reasoning.pt
probe_data/{model}/train_labels_no_reasoning.json
probe_data/{model}/test_labels_no_reasoning.json
```

### 4.4 Step 3 — Probe training

기본 pipeline command는 다음 설정을 사용한다.

```text
mode        no_reasoning
features    all layers flattened in layer-major order
reg         10,000
C           1 / reg = 0.0001
classifier  L2 LogisticRegression
train       900 tasks
test        2,250 tasks
validation  없음
```

Checkpoint에는 다음 field가 저장된다.

```text
coef
intercept
scaler_mean
scaler_scale
C
mode
layer="all"
n_layers
```

다음 provenance는 checkpoint에 없다.

```text
model ID와 revision
dataset ID와 revision
train/test task ID와 hash
label prompt와 parser version
generation seed
hidden size
scikit-learn version
source Git commit
```

### 4.5 Step 4 — Probe&Prefill

Threshold는 `0.1, 0.3, 0.5, 0.7, 0.9`, temperature는 `2.0`이다.

```text
z = scaled_feature · weight + bias
p = sigmoid(z / T)

p < τ   → no-tool prefill
p ≥ τ   → use-tool prefill
```

각 threshold command가 별도 process이므로 model도 threshold마다 다시 load된다. Prefill decision은 process 시작 시 precomputed hidden 전체에 대해 한 번 만들고, 동일 decision을 세 generation run이 공유한다.

- 모든 model: soft prefill 5개 threshold
- Llama single-hop: hard prefill 5개 threshold 추가

여기서 hard prefill도 constrained decoding이나 외부 hard router가 아니다. `\boxed{`, `<tool_call>` 또는 JSON 시작 문자열을 먼저 붙이는 더 강한 prefix다. Model이 malformed continuation을 만들 가능성은 남아 있다.

### 4.6 Step 5 — Plot

`plot_figures.py`는 저장된 `_metrics.json`을 그대로 plot하지 않고 raw episode JSON을 다시 읽어 accuracy와 tool calls를 계산한다. PDF와 PNG를 생성한다.

## 5. Single-hop 전체 규모

여기서 **task episode**는 dataset task 하나를 runner가 한 번 평가한 단위다. 한 episode 안에서 발생하는 재시도, tool response와 여러 generation round는 별도 episode로 세지 않았다. Hidden extraction용 forward pass도 아래 generation episode 수에는 포함하지 않는다.

기본 model 하나의 generation episode 수는 다음과 같다.

| 구간 | Qwen 계열 | Llama 계열 |
|---|---:|---:|
| Baseline | 67,500 | 67,500 |
| Label generation | 3,150 | 3,150 |
| Soft Probe&Prefill | 33,750 | 33,750 |
| Hard Probe&Prefill | 없음 | 33,750 |
| 합계 | 104,400 | 138,150 |

기본 여섯 model 전체는 multi-round 내부 call을 세기 전에도 약 `693,900` task episode다. 이것이 전체 pipeline을 첫 확인 명령으로 사용하지 않는 이유다.

## 6. Multi-hop pipeline

Multi-hop runner의 표면적인 여섯 단계와 실제 downstream 연결은 다르다.

| Step | 생성 내용 | 이후 steering에서 사용 여부 |
|---|---|---|
| 1 | 10 baseline × 3 runs | Plot에 사용 |
| 2 | Multi-hop train/test label과 hidden | Step 3·4·5에서 사용 |
| 3 | Multi-hop train 180개로 in-domain probe 학습 | **최종 steering에서 미사용** |
| 4 | Single-hop probe의 multi-hop transfer accuracy/AUROC | 진단 JSON만 생성, Step 5가 읽지 않음 |
| 5 | Single-hop probe로 multi-hop Probe&Prefill | 최종 probe curve 생성 |
| 6 | Raw outputs plot | 최종 figure |

즉 실제 연결은 다음과 같다.

```text
multi-hop probe checkpoint ──X──> Step 5

single-hop probe
  ├─> transfer diagnostic JSON
  └─> multi-hop prefill decisions ─> generation ─> plot
```

추가 차이:

- Single-hop probe checkpoint가 먼저 없으면 full multi-hop runner가 Step 4에서 종료된다.
- Llama도 multi-hop Step 5에서는 soft prefill만 실행한다.
- Probe score는 task 시작 전 initial hidden에서 한 번 계산한다.
- 각 hop마다 hidden을 다시 읽고 routing하는 per-hop probe가 아니다.

따라서 논문 Appendix C의 in-domain multi-hop probe 결과와 current default runner의 single→multi transfer 실험을 같은 것으로 취급하지 않는다.

Multi-hop test는 450개, train은 180개다. Model 하나의 task episode 수는 다음과 같다.

| 구간 | 계산 | Episode 수 |
|---|---:|---:|
| Baseline | 5 prompt × 2 reasoning × 3 runs × 450 test | 13,500 |
| Label generation | 180 train + 450 test | 630 |
| Soft Probe&Prefill | 5 thresholds × 3 runs × 450 test | 6,750 |
| 합계 |  | 20,880 |

여섯 model의 multi-hop은 `125,280` task episode이고, single-hop과 합친 기본 pipeline 전체는 약 `819,180` task episode다. 이 수치 역시 episode 내부의 여러 generation round와 hidden extraction forward는 포함하지 않는다.

## 7. Artifact contract

### 7.1 Dataset row

Local JSON에서 evaluator가 기대하는 핵심 구조:

```text
id
difficulty
multi_step
instruction
environments[]
  name
  tools[]
  parameters
expected
  answer
  steps[]  # multi-hop에서 주로 사용
tags[]
```

Local file이 없으면 basename으로 Hugging Face config와 split을 추론해 `cesun/When2Tool`을 내려받는다. 이 호출에는 `revision=`이 없다. 반대로 같은 이름의 local file이 있으면 revision이나 checksum 확인 없이 local file을 우선한다.

### 7.2 Episode output

평가가 끝난 task row에는 다음 값이 추가된다.

```text
rounds
final_response
tool_calls
generation_tokens
prefill_tokens
token_cost
prompt_mode
reasoning_mode
trace  # lite/full mode
```

`n_runs=3`이면 main output은 `run_0`, `run_1`, `run_2` 아래에 episode list를 둔다. `by_env`와 `by_difficulty` 파일은 첫 run만 저장한다.

### 7.3 Probe evaluation output

```text
outputs/{model}/probe_guided_t{threshold}_temp2.0_{mode}__current.json
outputs/{model}/probe_guided_t{threshold}_temp2.0_{mode}__current_metrics.json
```

Filename에 model revision, dataset revision, probe hash, hidden source와 generation seed가 없으며 동일 이름 재실행은 기존 결과를 덮어쓴다.

Per-task probe probability와 predicted route도 episode에 저장되지 않는다. Aggregate `skip_tool/use_tool` count만 metric file에 들어가므로 사후 failure audit에 충분하지 않다.

### 7.4 기본 pipeline의 산출물 경로

`{model_name}`은 model argument의 마지막 path component다. 예를 들어 `Qwen/Qwen3-1.7B`는 `Qwen3-1.7B`가 된다.

| 단계 | 기본 경로 |
|---|---|
| Baseline raw | `outputs/{model_name}/{prompt_mode}__{reasoning_mode}.json` |
| Baseline metrics | `outputs/{model_name}/{label}_metrics.json` |
| Baseline tables | `outputs/{model_name}/{label}_settings_table.{json,md}` |
| Baseline groups | `outputs/{model_name}/{label}_by_env/*.json`, `outputs/{model_name}/{label}_by_difficulty/*.json` |
| Label raw | `probe_data/{model_name}/{train,test}_no_tool_outputs.json` |
| Hidden | `probe_data/{model_name}/{train,test}_hidden_no_reasoning.pt` |
| Label/meta | `probe_data/{model_name}/{train,test}_labels_no_reasoning.json` |
| Probe checkpoint | `probe_data/{model_name}/probe_no_reasoning.pt` |
| Probe metrics | `probe_data/{model_name}/probe_results_no_reasoning.json` |
| Probe&Prefill raw | `outputs/{model_name}/probe_guided_t*_temp2.0_{soft,hard}__current.json` |
| Probe&Prefill metrics | 위 raw stem 뒤의 `_metrics.json` |
| Multi-hop feature/probe | `probe_data/{model_name}_multihop/...` |
| Multi-hop in-domain probe | `probe_data/{model_name}_multihop/probe_no_reasoning.pt` |
| Multi-hop probe metrics | `probe_data/{model_name}_multihop/probe_results_no_reasoning.json` |
| Transfer diagnostic | `outputs/{model_name}_multihop/transfer_no_reasoning.json` |
| Multi-hop Probe&Prefill | `outputs/{model_name}_multihop/probe_guided_t*_temp2.0_soft__current.json` |
| Figures | `figures/{model_name}_tradeoff.{pdf,png}`, `{model_name}_multihop_tradeoff.{pdf,png}` |

`summarize_settings.py`는 pipeline이 자동으로 실행하지 않는 선택적 사후 명령이다. 또한 `--steps`로 중간 단계만 실행할 수 있지만 artifact prerequisite를 전부 검증하지 않으므로, 단계별 실행 시 manifest validator가 필요하다.

## 8. Metric이 실제로 의미하는 것

### Accuracy

Model이 `\boxed{...}`를 출력해야 final answer로 인정한다. Structured Python literal이면 exact structure로, 그 외에는 소문자·공백·일부 LaTeX를 정리한 exact string으로 비교한다. Numeric tolerance는 없다.

### Tool calls

Tool-call parser와 실행 전 policy 검사를 통과해 `route_tool_call()`이 시도된 call 수다. Allowed environment에 없는 tool, 잘못된 argument와 tool runtime error도 이 시점 뒤에는 call로 센다. 다음은 세지 않을 수 있다.

- Reasoning policy 때문에 실행 전에 거절된 call
- `hard_no_tool`에서 거절된 call
- Parser가 tool call로 인식하지 못한 malformed output

### ToolCallRate

Precision이나 recall이 아니다.

```text
실제 route된 call 수 / expected step 수
```

중복 call이 있으면 1보다 커질 수 있다.

### Token cost

공식 code 내부 proxy다.

```text
generation_tokens + 0.2 × prefill_tokens
```

`prefill_tokens`라는 이름과 달리 initial system/user prompt나 probe prefix를 뜻하지 않는다. State machine이 round 사이에 추가한 tool response와 retry message만 여기에 들어간다. Probe prefix는 vLLM output의 `raw_text` 앞에 다시 붙어 `generation_tokens`로 잘못 분류되고, 각 round의 전체 input prompt는 세지 않는다. 따라서 실제 API 비용이나 end-to-end token usage로 사용하면 안 된다.

## 9. Dependency와 platform

### 9.1 공식 requirements

| Package | 공식 지정 |
|---|---|
| PyTorch | `2.6.0` |
| Transformers | `4.55.2` |
| vLLM | `0.8.5` |
| Accelerate | `1.13.0` |
| datasets | version 미고정 |
| matplotlib | version 미고정 |
| scikit-learn | version 미고정 |
| NumPy | 직접 import하지만 direct dependency에 없음 |

Python version, platform marker, package hash와 transitive dependency lock이 없다.

### 9.2 현재 local environment에서 관찰한 사실

```text
OS              macOS arm64
Chip            Apple M4 Max
Unified memory  64 GB
기본 Python     3.14.6
uv Python       3.11 사용 가능
가용 disk       약 1.1 TiB
```

개인 식별 hardware ID는 기록하지 않았다.

### 9.3 공식 pipeline과 Mac의 호환성

`vllm==0.8.5`는 Python `>=3.9,<3.13`이고 PyPI wheel은 Linux x86-64용이다. 해당 version의 공식 문서는 Apple Silicon을 experimental CPU source build로 설명하고, macOS CPU backend는 FP32/FP16만 지원한다고 명시한다. 공식 runner는 vLLM BF16을 사용한다.

또한 baseline generation용 `HFAgentBackend`는 CUDA가 없으면 전달된 `mps` 대신 CPU를 선택한다. 따라서 이 backend에 `--device mps`만 붙여서는 Apple GPU를 쓸 수 없다. Hidden extractor는 별도의 `device_map="auto"` path이므로 실제 MPS placement는 runtime에서 따로 확인해야 한다.

| 작업 | 현재 official code를 수정하지 않을 때 |
|---|---|
| Dataset parsing | Dependency가 있으면 가능성 높음, 아직 미실행 |
| Probe training/plot | Hidden artifact가 있으면 CPU 가능, 아직 미실행 |
| vLLM label generation | 수정 없는 BF16 official path는 미지원 |
| vLLM Probe&Prefill | 수정 없는 BF16 official path는 미지원 |
| Baseline `HFAgentBackend`의 MPS | Code가 CPU로 강제하므로 불가능 |
| Hidden extractor의 MPS | `device_map="auto"` placement를 아직 미검증 |
| 전체 one-command pipeline | 공식 BF16·vLLM 조건으로는 미지원 |
| 독립 HF/MPS smoke | 현실적이지만 아직 검증 전 |

이는 Apple Silicon에서 vLLM 자체가 절대 실행 불가능하다는 뜻이 아니다. Source-build CPU FP16/FP32는 문서상 별도 실험 경로지만, 논문의 BF16·GPU path와 다른 조건이고 이 프로젝트에서는 아직 실행하지 않았다.

근거: [vLLM 0.8.5 CPU installation](https://docs.vllm.ai/en/v0.8.5/getting_started/installation/cpu.html), [vLLM 0.8.5 PyPI files](https://pypi.org/project/vllm/0.8.5/), [PyTorch 2.6.0 PyPI files](https://pypi.org/project/torch/2.6.0/), [PyTorch 2.6 MPS backend](https://docs.pytorch.org/docs/2.6/notes/mps.html).

## 10. Model checkpoint 규모의 대략적인 proxy

아래는 분석일의 Hugging Face `safetensors` metadata에 표시된 저장 tensor element 수에 `2 bytes`를 곱한 단순 BF16 serialization proxy다. Tied embedding처럼 runtime에서는 공유할 weight가 checkpoint에 중복 저장될 수 있으므로 unique parameter 수나 runtime memory의 하한이 아니다. 실제 shard header와 dtype별 file size도 다시 확인해야 한다. KV cache, activation, allocator, tokenizer와 OS memory는 포함하지 않는다.

| Model | 저장 tensor element 수 | BF16 직렬화 단순 proxy |
|---|---:|---:|
| Qwen3-1.7B | 약 2.03B | 약 3.78 GiB |
| Qwen3-4B-Instruct | 약 4.02B | 약 7.49 GiB |
| Qwen3-14B | 약 14.77B | 약 27.51 GiB |
| Qwen3-32B | 약 32.76B | 약 61.02 GiB |
| Llama-3.1-8B | 약 8.03B | 약 14.96 GiB |
| Llama-3.3-70B | 약 70.55B | 약 131.42 GiB |

Qwen3-1.7B는 model card상 약 1.7B-parameter model이지만 현재 checkpoint metadata에는 embedding과 LM head 등 약 2.03B tensor element가 잡힌다. Config는 28 transformer layers와 hidden size 2,048다. Embedding을 포함한 29개 layer를 FP32로 저장하면 single-hop 3,150개 hidden artifact는 약 `713.7 MiB`다. 12개 smoke sample은 약 `2.72 MiB`다.

64 GB unified memory에서 Qwen3-1.7B batch 1의 짧은 HF/MPS smoke는 현실적인 후보지만 아직 측정하지 않았다. Qwen3-32B의 약 `61.02 GiB` proxy는 물리 memory의 약 95%라 OS, KV cache와 activation 공간이 사실상 남지 않아 실용적 실행 후보가 아니다. Llama-70B의 약 `131.42 GiB` proxy는 weight serialization 규모부터 물리 memory를 넘는다.

Model metadata 출처(2026-08-07 조회): [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507), [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B), [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B), [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct), [Llama-3.3-70B-Instruct](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct).

## 11. Reproduction-critical findings

아래는 runtime으로 확인한 bug report가 아니라 고정 SHA source에서 확인한 static risk다.

### 11.1 Generation seed가 없다 — 높음

Baseline과 Probe&Prefill은 같은 model object를 세 번 호출하지만 `run_idx`를 generation seed로 전달하지 않는다. vLLM `SamplingParams`에도 seed가 없다. 이를 “고정된 세 seed 실험”이라고 부르면 안 된다.

Probe의 sklearn `random_state=42`와 data generator의 seed는 generation seed 문제를 해결하지 않는다.

### 11.2 Model·dataset revision이 없다 — 높음

`from_pretrained()`와 `load_dataset()`에 revision이 없다. Output에도 resolved revision이 남지 않는다. `trust_remote_code=True`까지 사용하므로 upstream change가 behavior와 실행 code를 바꿀 수 있다.

### 11.3 Label/feature/eval protocol이 다르다 — 높음

```text
label       hard_no_tool user policy + vLLM
feature     current user policy + Hugging Face
downstream  current policy + prefill + vLLM
```

Label은 최대 12 round이고 baseline과 Probe&Prefill은 기본 최대 10 round다. 이 차이는 model capability 신호와 prompt/backend·retry budget 차이를 섞을 수 있다. Reference path와 prompt/backend/round-matched control을 별도로 실행해야 한다.

### 11.4 Llama prompt·format path가 일치하지 않는다 — 높음

Hidden extractor는 model family와 무관하게 고정 XML system prompt를 사용한다. Label용 `AgentModel`은 Llama native system prompt를 고르지만, 이어지는 `evaluate_batched()`에는 detected `tool_format`을 넘기지 않아 state machine 기본값인 XML을 쓴다.

다만 `hard_no_tool`에서는 tool call을 response packaging 전에 거절하므로 이 state value가 현재 label 자체를 바꾼다고 정적 분석만으로 단정할 수는 없다. 확정할 수 있는 것은 hidden extraction의 XML 고정과 label path 내부의 system/state-format 불일치다. 일반 Llama baseline과 downstream은 native path를 쓰므로 runtime control이 필요하다.

### 11.5 Llama native tool-call parser가 nested JSON을 놓칠 수 있다 — 높음

Bare JSON 전체만 출력하면 먼저 전체 문자열을 parse하므로 nested `arguments`도 처리할 수 있다. 그러나 reasoning text 뒤에 native JSON call이 오는 경우 전체 parse는 실패하고, fallback regex `\{[\s\S]*?\}`는 첫 번째 닫는 brace에서 멈춘다. Nested argument object가 있으면 바깥 JSON을 중간에서 잘라 valid call을 content로 오인할 수 있다. 그 call은 실행·집계되지 않는다.

우리 parser는 regex로 JSON nesting을 흉내 내지 않고 native structured output을 우선하며, text fallback에는 brace-aware decoder와 nested-argument test를 둔다.

### 11.6 All-layer scaler 계약 차이 — 높음

All-layer branch는 scaler A를 적용한 뒤 공통 training 함수 안에서 scaler B를 다시 fit한다. Classifier와 보고 metric은 `B(A(X))`에서 만들어지지만 checkpoint에는 A만 저장되고 Probe&Prefill은 `A(X)`에 classifier를 적용한다.

두 번째 변환이 거의 identity일 수 있어도 학습과 inference code contract는 동일하지 않다. 우리 reference probe에서는 하나의 preprocessing pipeline만 fit·serialize하고 equivalence test를 만든다.

### 11.7 Missing ID가 hidden-label alignment를 손상할 수 있다 — 높음

No-tool output이 없는 task는 label/meta에서는 건너뛰지만 hidden buffer는 원래 index에 쓴다. 마지막에는 앞에서 `label 수`만큼 tensor를 자른다. 중간 ID 하나가 빠지면 hidden, label과 task ID가 어긋날 수 있다.

우리 구현은 ID 기반 join, 길이·중복·set equality assertion을 사용하고 누락 시 즉시 실패한다.

### 11.8 Artifact compatibility 검증이 없다 — 높음

Probe evaluation은 task file, hidden tensor, label JSON과 checkpoint가 같은 model/dataset에서 왔는지 검증하지 않는다. ID가 다른 task는 prefill 없이 지나갈 수 있고 extra score는 버려진다.

### 11.9 Reasoning/no-reasoning raw filename 충돌 — 중간

두 mode가 `train_no_tool_outputs.json`, `test_no_tool_outputs.json`을 공유한다. Phase를 나눠 실행하거나 mode를 연속 생성하면 이전 raw output을 다른 mode의 feature와 조합할 수 있다.

### 11.10 Prefill이 이후 모든 round의 reasoning 검사를 우회한다 — 높음

Prefill은 첫 round prompt에만 들어가지만 `has_prefill` state가 episode 끝까지 유지된다. 그 결과 initial prefix뿐 아니라 후속 round 전체에서 reasoning validation이 꺼진다. No-reasoning baseline과 비교 조건이 달라질 수 있다.

### 11.11 실패한 tool도 success state로 표시된다 — 중간

`route_tool_call()`이 unavailable tool, argument error 또는 runtime error를 반환해도 state는 무조건 `_last_tool_success=True`가 된다. 그러면 다음 round의 tool call이나 boxed answer가 reasoning validation을 우회할 수 있다. Result의 `success`를 검사하고 성공·실패 transition을 분리해야 한다.

### 11.12 Hard prefill은 실제 강제가 아니다 — 중간

문자열 prefix를 붙일 뿐 grammar-constrained decoding이나 route lock이 없다. “override 불가능”이라고 표현하지 않는다.

### 11.13 Multi-hop은 task-level 한 번만 probe한다 — 중간

Initial prompt hidden으로 한 번 decision하고 세 hop 전체를 진행한다. 우리 계획의 per-step routing과 다른 실험이다.

### 11.14 Metric provenance가 부족하다 — 중간

Per-task probability, route decision, seed, latency와 full token accounting이 없다. Plot code는 probe prompt mode를 curve key에서 제외하므로 여러 prompt 결과를 같은 directory에 두면 curve가 섞일 위험도 있다.

### 11.15 Output overwrite 위험 — 중간

Filename에 revision, sample manifest, seed와 probe hash가 없다. Transfer output도 source probe가 달라도 같은 mode 이름으로 덮어쓸 수 있다.

### 11.16 Documentation drift — 낮음

- Shell comment는 기본 model이 세 개라고 쓰지만 실제 여섯 개다.
- 미등록 `qwen2.5-7b` alias 예제가 남아 있다.
- All-layer branch comment는 PCA를 말하지만 PCA code는 없다.
- Qwen 4B actual mapping `2507`과 figure label `0527`이 다르다.

## 12. Safety finding: CodeExecutor는 sandbox가 아니다

`CodeExecutorEnv`는 model이 만든 Python code를 현재 evaluator process에서 full builtins와 함께 `exec()`한다.

실제 제한은 Unix `SIGALRM` 기반 5초 timeout 정도다. 다음 격리는 없다.

- 별도 process 또는 container
- Filesystem read/write 제한
- Network 차단
- Subprocess 차단
- Memory limit
- System call 제한

Tool response metadata의 `sandbox=true`, `memory_limit_mb=256`은 실제 enforcement가 아니라 반환 문자열이다.

따라서 다음 원칙을 고정한다.

1. Local Phase 1 smoke에서 `CodeExecutorEnv`를 제외한다.
2. 공식 full reference run도 disposable container/VM, network off, read-only filesystem과 resource limit 없이는 실행하지 않는다.
3. 우리 code executor가 필요해지면 별도 process isolation을 먼저 설계한다.
4. `CalculatorEnv`도 trusted fixture만 사용하고 exponent·input·time limit을 별도로 둔다.

## 13. Reuse boundary

공식 GitHub code에는 software license가 확인되지 않는다. Dataset card의 MIT license를 source code에 확대 적용하지 않는다.

### 직접 사용할 수 있는 외부 artifact

- MIT로 표시된 When2Tool dataset row와 schema — 고정 revision 사용. Row를 fixture로 재배포하면 source revision, attribution과 license/copyright notice를 함께 보존한다.
- 각 license 조건을 확인한 model과 dependency
- 논문에 공개된 algorithm, 실험 설정과 수치

### 외부 reference로만 사용할 것

- 공식 Python/Shell source
- Prompt와 parser implementation
- Environment implementation
- Plotting implementation

필요한 경우에도 고정 SHA external checkout에서 behavior만 확인하고 우리 tracked tree로 복사하지 않는다.

### 우리 repository에서 독립 구현할 것

- Revision/checksum을 검증하는 dataset adapter
- Device/dtype detection과 backend abstraction
- Model loader와 hidden-state extractor
- Label generator와 protocol metadata
- sklearn reference probe와 PyTorch probe
- Threshold evaluation과 per-task trace
- Safe tool executor
- Metrics와 eval harness
- Experiment manifest와 artifact validator

이미 공식 source를 읽었으므로 법률적 의미의 엄격한 clean-room 구현이라고 부르지 않는다. 정확한 표현은 **spec-driven independent reimplementation**이다.

## 14. Phase 1 최소 smoke-test 계획

### 목적

논문 성능을 측정하는 실험이 아니라 다음 연결이 local machine에서 작동하는지 확인하는 engineering smoke test다.

```text
고정 dataset row
  → schema validation
  → tokenizer/chat template
  → no-tool generation과 exact evaluator
  → model-specific label
  → all-layer hidden extraction
  → ID 기반 save/reload 검증
```

### 고정할 조건

| 항목 | Phase 1 선택 |
|---|---|
| Python | uv-managed 3.11 |
| Model | `Qwen/Qwen3-1.7B` |
| Model revision candidate | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| Dataset | `cesun/When2Tool`, `single_hop/train` |
| Dataset revision | `4a6d05f2ac8fc366c9fe5760c395ebe0f0320537` |
| Sample | `CalculatorEnv` 12개, difficulty별 4개 |
| Sample order | ID sort 후 manifest와 checksum 저장 |
| Backend | 우리 Hugging Face wrapper |
| Device·dtype | MPS이면 FP16 engineering adaptation, CPU fallback이면 FP32 또는 runtime에서 검증한 BF16 |
| Batch | 1 |
| Context cap | 4,096 |
| Max new tokens | 128 |
| Seed | 명시적 고정, generation config와 함께 기록 |
| Tool | Resource limit을 둔 trusted calculator만 |

MPS의 FP16은 논문·공식 runner의 BF16과 다른 engineering smoke 조건이다. 실제 선택과 fallback 이유를 manifest에 기록한다. Model revision candidate는 다운로드 직전에 license와 artifact 존재 여부를 다시 확인하고 weight를 repository에 bundle하지 않는다.

### 검증 항목

1. 정확히 12개 ID와 difficulty 분포가 manifest에 기록되는가?
2. Dataset schema와 JSON field를 안전하게 decode하는가?
3. Tokenizer와 chat template가 model revision에 맞게 동작하는가?
4. No-tool output과 exact evaluator가 label을 만든 근거를 남기는가?
5. Hidden state tuple 길이가 `29`인가?
6. 각 last-token vector shape가 `2048`인가?
7. 저장 hidden artifact가 CPU FP32인가?
8. 저장 tensor가 sample ID·label과 ID 기반으로 다시 join되는가?
9. Model/dataset revision, device, dtype, seed, Git commit이 manifest에 남는가?
10. 동일 seed 재실행에서 deterministic 여부가 기록되는가?
11. 실패하면 partial artifact를 성공 결과처럼 남기지 않는가?

12개 label이 한 class로만 나오면 probe 성능을 억지로 계산하지 않는다. Phase 1은 probe training 단계가 아니며, 필요하면 별도 합의 후 안전한 environment를 추가한다.

### Phase 1에서 제외

- vLLM 설치와 official runner 실행
- Test split 성능 보고
- Probe 학습과 AUROC
- Threshold sweep
- Multi-hop
- Llama와 대형 Qwen
- `CodeExecutorEnv`
- 논문 수치와 비교
- Cloud GPU provision 또는 비용 지출

## 15. Phase 0-B 완료 조건

- [x] 고정 SHA의 repository structure 확인
- [x] Single-hop 5단계 command와 artifact 연결 추적
- [x] Multi-hop 6단계의 실제 dead/transfer path 확인
- [x] Label, hidden, probe, prefill의 실제 protocol 설명
- [x] Dependency와 local hardware compatibility 분석
- [x] 예상 artifact와 checkpoint serialization 규모 proxy 계산
- [x] Reproduction risk와 safety risk 기록
- [x] Reference와 independent implementation 경계 확정
- [x] Phase 1 최소 smoke-test 범위 확정
- [ ] Dependency 설치와 runtime compatibility 확인 — Phase 1
- [ ] Dataset/model download와 smoke 실행 — Phase 1

## 16. Primary sources

- [When2Tool official repository at analyzed SHA](https://github.com/Trustworthy-ML-Lab/when2tool/tree/66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c)
- [Official requirements.txt](https://github.com/Trustworthy-ML-Lab/when2tool/blob/66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c/requirements.txt)
- [Official single-hop pipeline](https://github.com/Trustworthy-ML-Lab/when2tool/blob/66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c/run_pipeline.sh)
- [Official multi-hop pipeline](https://github.com/Trustworthy-ML-Lab/when2tool/blob/66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c/run_multihop_pipeline.sh)
- [Official dataset generation entrypoint](https://github.com/Trustworthy-ML-Lab/when2tool/blob/66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c/generate_data.sh)
- [Official feature extractor](https://github.com/Trustworthy-ML-Lab/when2tool/blob/66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c/src/extract_features.py)
- [Official probe trainer](https://github.com/Trustworthy-ML-Lab/when2tool/blob/66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c/src/train_probe.py)
- [Official Probe&Prefill evaluator](https://github.com/Trustworthy-ML-Lab/when2tool/blob/66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c/src/run_probe_eval.py)
- [Official model wrapper](https://github.com/Trustworthy-ML-Lab/when2tool/blob/66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c/src/model.py)
- [Official shared utilities](https://github.com/Trustworthy-ML-Lab/when2tool/blob/66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c/src/utils.py)
- [When2Tool dataset at fixed revision](https://huggingface.co/datasets/cesun/When2Tool/tree/4a6d05f2ac8fc366c9fe5760c395ebe0f0320537)
- [Qwen3-1.7B at Phase 1 candidate revision](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e)
- [vLLM 0.8.5 CPU installation](https://docs.vllm.ai/en/v0.8.5/getting_started/installation/cpu.html)
- [vLLM 0.8.5 PyPI release](https://pypi.org/project/vllm/0.8.5/)
- [PyTorch 2.6.0 PyPI release](https://pypi.org/project/torch/2.6.0/)
- [PyTorch 2.6 MPS backend](https://docs.pytorch.org/docs/2.6/notes/mps.html)
