# When2Tool Paper Reproduction Notes

## 문서 상태

- 분석 단계: Phase 0 — 논문 원문과 공식 코드 정적 분석 완료
- 기준 논문: arXiv `2605.09252v2` (2026-05-20)
- 분석일: 2026-08-07 KST
- 공식 코드 실행 여부: 실행하지 않음
- 우리 프로젝트의 재현 결과: 아직 없음
- 공식 코드 정밀 분석: [`OFFICIAL_CODE_ANALYSIS.md`](OFFICIAL_CODE_ANALYSIS.md)

> 이 문서의 수치는 모두 원 논문이 보고한 값이거나 원 논문 표에서 다시 계산한 값이다. 우리 프로젝트가 재현한 성능으로 해석하면 안 된다.

## 1. 논문 식별과 계획서 정정

계획서에 적힌 `When2Tool: Tool Necessity Prediction for LLM Agents`는 공식 논문 제목이 아니다.

- 정식 제목: **LLM Agents Already Know When to Call Tools — Even Without Reasoning**
- 저자: Chung-En Sun, Linbo Liu, Ge Yan, Zimo Wang, Tsui-Wei Weng
- 소속: University of California, San Diego
- 공개 상태: arXiv preprint, 확인된 별도 학회 게재 정보 없음
- `When2Tool`: 논문이 제안한 benchmark 이름
- `Probe&Prefill`: 논문이 제안한 intervention 이름

근거: [arXiv v2 metadata](https://arxiv.org/abs/2605.09252v2), [저자 프로젝트 페이지](https://lilywenglab.github.io/when2tool/).

이 구분은 중요하다. 우리 계획의 PyTorch probe, hard router, LangGraph workflow는 원 논문의 방법 그 자체가 아니라 일부는 독립 재구현이고 일부는 확장이다.

## 2. Problem

기존 tool-use benchmark는 대체로 “주어진 tool을 올바르게 호출하고 사용할 수 있는가?”를 묻는다. 이 논문은 그보다 앞선 의사결정을 다룬다.

> 현재 task에서 model이 직접 답해야 하는가, 아니면 외부 tool을 호출해야 하는가?

문제는 다음과 같다.

1. Tool을 사용할 수 있게 하면 model이 직접 풀 수 있는 문제에서도 호출하는 경향이 있다.
2. Prompt로 호출을 억제하면 불필요한 호출뿐 아니라 어려운 task의 필요한 호출도 줄어든다.
3. 먼저 이유를 설명하도록 해도 model family와 tool-call protocol에 따라 행동이 크게 무너질 수 있다.
4. 따라서 model이 필요성을 내부적으로 구분하지 못하는 것인지, 구분하지만 generation 행동으로 옮기지 못하는지를 분리해야 한다.

근거: [논문 Introduction과 Sections 2–3](https://arxiv.org/html/2605.09252v2).

## 3. Research Questions and Hypotheses

논문에는 독립된 `Hypothesis` 절이 없다. 아래는 연구 질문과 실험으로부터 정리한 가설이며, 논문의 표현을 그대로 옮긴 문장이 아니다.

### H1 — Decodability

Generation 이전 hidden representation에는 해당 model이 tool 없이 task를 해결할 수 있는지와 관련된 신호가 존재한다.

### H2 — Linear accessibility

그 신호는 복잡한 별도 model이 아니라 linear classifier로도 구분할 수 있다.

### H3 — Knowing–doing gap

Hidden state에서 구분 가능한 정보와 실제 generation 중 tool을 호출하는 행동 사이에는 차이가 있을 수 있다.

### H4 — Steering utility

Probe score를 응답 시작 부분에 주입하면 prompt-only 또는 verbal reasoning보다 accuracy와 tool-call 수의 trade-off를 세밀하게 조절할 수 있다.

`H1–H4`는 아직 우리 실험으로 확인되지 않았다.

## 4. 가장 중요한 정의: tool necessity label

When2Tool 원본 row에는 고정된 `tool_required` label이 없다. 논문은 각 대상 model을 tool 없이 먼저 실행해 label을 생성한다.

Model을 `m`, task를 `x`라고 하면 다음처럼 정리할 수 있다.

```text
y_m(x) = 0  if model m answers x correctly without tools
y_m(x) = 1  if model m fails x without tools
```

- `0`: 해당 조건에서 tool-unnecessary
- `1`: 해당 조건에서 tool-necessary

따라서 `tool necessity`는 task만의 영구적인 속성이 아니다. Model checkpoint, prompt, chat template, decoding, parser와 실행 seed가 달라지면 label도 달라질 수 있다. 논문의 easy/medium/hard는 task 생성 난이도이고, 실제 binary label과 동일하지 않다.

근거: [논문 Section 4](https://arxiv.org/html/2605.09252v2), [공식 dataset schema](https://huggingface.co/datasets/cesun/When2Tool).

## 5. When2Tool benchmark

### 5.1 구성

| 범주 | 묻는 자기 평가 | Single-hop 환경 | Multi-hop 환경 |
|---|---|---|---|
| Computational scale | “내가 직접 계산할 수 있는가?” | Calculator, Statistics, Counting, Matrix, Prime | ChainedCalculator |
| Knowledge boundary | “내가 이 정보를 알고 있는가?” | Retriever, HistoricalYear, GameRule, Hash, Decoding | ChainedRetriever |
| Execution tracking | “이 절차를 안정적으로 수행할 수 있는가?” | ListManipulation, DateTime, CodeExecutor, Schedule, RegexMatch | ChainedCodeExecutor |

각 환경은 easy, medium, hard로 나뉜다. Multi-hop task는 앞 단계의 출력이 다음 단계 입력이 되는 3-hop chain이다.

### 5.2 Split과 크기

| Config | Train | Test | Validation |
|---|---:|---:|---:|
| Single-hop 15개 환경 | 900 | 2,250 | 없음 |
| Multi-hop 3개 환경 | 180 | 450 | 없음 |
| 합계 | 1,080 | 2,700 | 없음 |

환경·난이도 조합마다 train 20개와 test 50개가 있다. 논문은 fixed seed로 task를 생성하고, 정답을 number/string/list 같은 exact-form으로 만들어 deterministic evaluator를 사용한다.

근거: [논문 Section 2와 Appendix A](https://arxiv.org/html/2605.09252v2), [공식 dataset card](https://huggingface.co/datasets/cesun/When2Tool).

### 5.3 공개 dataset row

공식 Hugging Face dataset의 주요 field는 다음과 같다.

```text
id
difficulty
multi_step
instruction
env_name
tools
parameters
answer
steps
tags
```

`tools`, `parameters`, `steps`, `tags`는 JSON이 문자열로 저장된 field다. Model별 `tool_necessary` label과 hidden state는 dataset에 포함되지 않으며 직접 생성해야 한다.

확인한 dataset revision: `4a6d05f2ac8fc366c9fe5760c395ebe0f0320537`.

## 6. Paper pipeline

```mermaid
flowchart TD
    A["When2Tool task"] --> B["Target model: forced no-tool answer"]
    B --> C["Deterministic answer evaluation"]
    C --> D["Model-specific binary label"]
    A --> E["Prompt encoding forward pass"]
    E --> F["Last input token hidden state from every layer"]
    F --> G["Concatenate and standardize features"]
    D --> H["L2 logistic regression training"]
    G --> H
    H --> I["Tool-necessity score p"]
    I --> J["Threshold decision"]
    J --> K["Soft or hard prefill"]
    K --> L["Model continues generation"]
    L --> M["Final answer, accuracy, tool-call count"]
```

Training과 inference를 구분하면 다음과 같다.

### Training

1. 대상 model에 no-tool 조건을 적용해 answer를 생성하고 정답 여부로 label을 만든다.
2. 같은 task를 feature-extraction 조건으로 다시 입력하고, 마지막 input token 위치에서 모든 layer hidden state를 가져온다.
3. Layer별 vector를 하나의 긴 feature vector로 concatenate한다.
4. `StandardScaler`로 feature를 표준화한다.
5. L2-regularized logistic regression을 학습한다.

여기서 “같은 task”와 “같은 prompt”를 구분해야 한다. 현재 공개 코드는 label 생성에 `hard_no_tool` prompt와 vLLM generation을 사용하지만, hidden feature에는 neutral `current` prompt와 Hugging Face extractor를 사용한다. 따라서 공개 artifact 생성 경로에는 prompt와 backend 차이가 섞여 있으며, exact reproduction과 통제 실험에서 별도로 다룰 confound다.

### Inference

1. Generation 전 prompt-encoding 과정에서 같은 hidden feature를 읽는다.
2. Probe가 tool-necessity score `p`를 출력한다.
3. Threshold `τ`로 direct/tool 쪽 steering을 선택한다.
4. 응답 시작 부분을 prefill하고 model이 뒤를 계속 생성한다.

근거: [논문 Sections 4–5](https://arxiv.org/html/2605.09252v2), [공식 프로젝트 설명](https://lilywenglab.github.io/when2tool/).

## 7. Hidden state와 probe의 정확한 설정

### Representation

- 위치: generation 전 마지막 input token
- 범위: embedding output을 포함한 모든 layer
- 결합: all-layer concatenation
- Ablation: middle layer 또는 last layer 하나만 사용한 probe도 비교

원 논문의 주 설정은 “last layer 하나의 final token”이 아니다.

### Classifier

- 구현: scikit-learn logistic regression
- 전처리: `StandardScaler`
- regularization: L2
- 기본 `λ=10,000`, sklearn 표기로 `C=0.0001`
- Single-hop train: 900 samples
- 별도 validation split: 없음
- 기본 temperature scaling: `T=2.0`

즉 계획서의 `torch.nn.Linear` probe는 교육적·엔지니어링적으로 가치가 있지만, 원 논문의 exact implementation은 아니다. 먼저 sklearn reference를 확인한 뒤 PyTorch 결과와 비교해야 한다.

근거: [논문 Section 4와 Appendix E](https://arxiv.org/html/2605.09252v2), [공식 repository](https://github.com/Trustworthy-ML-Lab/when2tool).

## 8. Probe&Prefill

Probe score를 `p=P(tool necessary)`로 표현하면 논문의 결정식은 다음과 같다.

```text
p < τ   → direct/no-tool prefill
p ≥ τ   → use-tool prefill
```

Soft mode는 direct 또는 tool 필요성을 암시하는 짧은 자연어 문장을 응답 앞에 넣는다. Model은 이를 무시할 수 있다. 논문의 hard mode는 direct answer 또는 tool-call 시작 형식을 더 강하게 유도한다. 현재 공개 구현은 grammar-constrained decoding이나 외부 hard router가 아니라 시작 문자열을 붙이는 방식이므로 malformed continuation 가능성까지 제거하지는 않는다.

이 방식은 별도 LangGraph router가 model의 경로를 직접 차단하는 구조가 아니다. 특히 soft mode에서는 probe와 다른 행동을 model이 선택할 수 있다.

논문은 threshold `0.1, 0.3, 0.5, 0.7, 0.9`를 비교한다. 위 식에 따르면 **`τ`가 커질수록 direct/no-tool 판정 범위가 넓어지고 tool call은 감소한다.**

근거: [논문 Section 5와 Appendix E](https://arxiv.org/html/2605.09252v2).

## 9. Baselines

논문의 기본 baseline은 별도의 `TOOL`/`DIRECT` binary router가 아니다.

### Prompt-only

Tool 사용 지침의 강도를 바꾼 다섯 mode를 비교한다.

1. Force
2. Default
3. Necessary
4. Sparse
5. No Tool

### Reason-then-Act

같은 다섯 mode 각각에 대해 tool 필요성을 먼저 말로 판단한 뒤 행동하도록 지시한다.

### 추가 비교

Appendix에서는 Search-o1 external evaluation과 supervised fine-tuning도 비교하지만, 핵심 baseline은 위 두 family다. 분석한 공식 code SHA에는 이 두 appendix 실험의 실행 코드가 없으므로 논문 설명만으로 별도 재구성해야 한다.

논문은 주요 downstream generation 평가를 세 seed로 반복해 mean과 standard deviation을 보고한다. 현재 공개 runner에서는 model별 label, hidden feature, probe artifact는 한 번 생성하고 downstream generation evaluation의 `n_runs=3`에만 세 반복을 적용하므로, label 안정성까지 세 seed로 검증한 것으로 해석하면 안 된다.

근거: [논문 Section 3과 Appendix A](https://arxiv.org/html/2605.09252v2).

## 10. Models

논문은 두 model family의 여섯 크기를 평가한다.

- Qwen3-1.7B
- Qwen3-4B-Instruct
- Qwen3-14B
- Qwen3-32B
- Llama-3.1-8B-Instruct
- Llama-3.3-70B-Instruct

공식 repository의 현재 Hugging Face mapping은 Qwen 4B에 `Qwen/Qwen3-4B-Instruct-2507`을 사용한다. 논문 figure 일부의 `Inst-0527` 표기와 일치하지 않는다. Phase 1에서는 실제 선택한 model의 immutable revision까지 manifest에 고정한다.

근거: [논문 Section 3.1](https://arxiv.org/html/2605.09252v2), [공식 repository supported models](https://github.com/Trustworthy-ML-Lab/when2tool#supported-models).

## 11. Metrics

### 원 논문의 핵심 metric

- Exact-form task accuracy
- Total 또는 average tool calls
- Accuracy change per saved call: `ΔAcc / -ΔTC`
- Probe AUROC
- Probe classification accuracy
- 반복 실행의 mean과 standard deviation
- 별도 appendix의 probe-only overhead

논문은 우리 계획서에 있는 precision, recall, F1, end-to-end p50/p95 latency, token usage, 실제 통화 비용을 핵심 결과로 보고하지 않는다. 이 항목들은 우리 extension이다.

### 우리 프로젝트에서 추가로 분리할 metric

- Absolute calls saved per task
- Baseline 대비 relative call reduction percentage
- Accuracy percentage-point change
- Routing precision/recall/F1
- Calibration: ECE 또는 Brier score
- End-to-end latency와 token/cost

`p`가 calibrated probability인지 논문에서 충분히 검증하지 않았으므로, calibration 전에는 `tool-necessity score`라고 부르는 편이 정확하다.

## 12. Paper-reported results — 아직 재현하지 않음

| 항목 | 논문 보고값 |
|---|---:|
| Single-hop all-layer probe AUROC 범위 | 0.894–0.957 |
| Single-hop probe classification accuracy 범위 | 0.847–0.892 |
| `τ=0.5` 평균 accuracy 변화 | -1.7 percentage points |
| `τ=0.5` 평균 tool-call 변화 | -0.48 calls/task |
| Probe-only 추가 overhead | 0.35–0.69 ms |

논문은 hidden-state label이 linearly decodable하다는 결과를 보고한다. 이것을 곧바로 “model이 필요성을 이해한다”는 강한 인과 주장으로 바꾸지 않는다.

근거: [논문 Tables 3–4와 Appendix F](https://arxiv.org/html/2605.09252v2).

## 13. Reproduction-critical inconsistencies and risks

### 13.1 Threshold 방향 설명 오류

논문의 식, 공식 코드, 결과표는 `p<τ → no tool`이며 큰 `τ`에서 tool call이 감소한다. 그러나 Section 5.1의 한 문장은 낮은 threshold가 더 많이 skip한다고 반대로 설명한다. 재현에서는 식과 표가 일치하는 방향을 사용하고 test로 고정한다.

### 13.2 “48% reduction” 단위 불명확

Abstract는 tool call을 `48%` 줄였다고 보고하지만, Table 4의 `τ=0.5` 결과는 평균 `-0.48 calls/task`다. 논문은 두 값의 관계나 `48%`의 정규화 공식을 설명하지 않는다. Table 8의 여섯 model 총합으로 우리가 다시 계산한 Default 대비 pooled relative reduction은 약 `36.8%`다.

따라서 `48%`는 산식이 불명확한 논문 보고값으로만 인용하고, 우리 재현 결과처럼 해석하지 않는다.

우리 결과에서는 다음 세 단위를 절대 섞지 않는다.

```text
calls saved per task
relative call reduction (%)
accuracy change (percentage points)
```

### 13.3 Validation split 부재

공식 dataset은 train/test만 제공한다. Threshold, temperature, regularization을 test 결과로 고르면 test overfitting이 생긴다. Reference reproduction은 paper 설정을 그대로 보고하되, 독립 실험에서는 train 일부를 validation으로 분리하고 test는 최종 평가에만 사용한다.

### 13.4 Model-adaptive label의 불안정성

한 번의 no-tool 실패에는 실제 capability 부족 외에도 sampling, 출력 형식, answer parser, chat template 오류가 섞일 수 있다. 여러 seed의 label 일치도와 protocol failure를 별도로 기록해야 한다.

또한 현재 공개 pipeline은 label에 `hard_no_tool`/vLLM 경로를, hidden feature에 neutral `current`/Hugging Face 경로를 사용한다. Probe가 동일 protocol의 capability 신호를 학습하는지 확인하려면 prompt와 backend를 맞춘 control이 필요하다.

### 13.5 Shortcut 또는 leakage 가능성

난이도가 숫자 크기, 문자열 길이, fictional entity, environment별 template에 드러날 수 있다. Probe가 model의 자기 인식 신호보다 표면 난이도 cue를 읽는지 확인하기 위해 다음 control이 필요하다.

- 표면 feature만 사용하는 baseline
- label shuffle
- environment/template group holdout
- 순수 held-out 환경만의 OOD metric

논문의 OOD aggregate에는 학습에 포함된 3개 환경과 held-out 2개 환경이 함께 들어가므로, aggregate와 순수 held-out 결과도 분리해야 한다.

### 13.6 Multi-hop paper/code 차이

논문 Appendix C는 180개 multi-hop train task로 in-domain probe를 학습했다고 설명한다. 그러나 현재 공식 `run_multihop_pipeline.sh`의 최종 Probe&Prefill 단계는 single-hop probe를 multi-hop으로 transfer하며, 앞 단계에서 학습한 multi-hop probe를 그 평가에 사용하지 않는다. 따라서 Appendix C의 in-domain reproduction과 현재 default runner의 transfer experiment를 별도 실험으로 정의해야 한다.

### 13.7 Overhead 주장의 적용 범위

논문의 `<1ms`는 이미 필요한 prompt prefill forward와 KV cache를 공유하고, hidden state 읽기와 probe 연산만 추가한다는 조건의 probe-only 수치다. Hidden-state extraction과 generation을 별도 pass/backend로 실행하면 end-to-end overhead가 달라지므로 직접 측정해야 한다.

현재 공개 pipeline은 Hugging Face 경로로 hidden state를 미리 추출한 뒤 별도의 vLLM generation 평가를 실행한다. 따라서 공개 runner 자체가 shared-prefill/KV-cache 통합 구현의 end-to-end latency를 입증하는 것은 아니다.

### 13.8 Model 및 artifact revision 부족

공식 code에는 model revision, 생성된 model별 labels, hidden states, probe checkpoints, 결과 파일이 포함되지 않는다. GPU 종류와 overhead 측정 hardware도 충분히 보고되지 않는다. 분석 시점의 code HEAD는 `66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c`이고 dataset revision은 `4a6d05f2ac8fc366c9fe5760c395ebe0f0320537`이다.

또한 논문 Appendix의 Search-o1 및 supervised fine-tuning 실행 코드는 이 code SHA에서 확인되지 않는다.

### 13.9 License 구분

Hugging Face dataset은 MIT로 표시되지만 공식 GitHub code repository에는 확인 가능한 software license가 없다. Dataset license를 code에 확대 적용하지 않으며, 공식 코드는 behavior와 schema를 연구하는 reference로만 사용한다.

### 13.10 논문의 적용 범위

Benchmark는 합성·통제 환경 중심이고, Search-o1 확장은 Qwen3-4B-Instruct 한 모델에 한정된다. Soft prefill은 instruction-following에 따라 무시될 수 있으며 closed API처럼 hidden state를 제공하지 않는 모델에는 같은 방법을 바로 적용할 수 없다.

논문에는 별도의 `Limitations` 절이 없으므로 위 항목들은 원문과 공개 artifact를 바탕으로 한 우리 분석이다.

## 14. ToolFailBench의 위치

ToolFailBench는 When2Tool의 dataset이나 appendix가 아니다. When2Tool v2 이후인 2026-07-06에 공개된 별도 논문이며, 우리 프로젝트가 계획한 external validation extension이다.

논문이 공개한 1,000개 case는 750개 failure trap과 250개 control로 구성되며 공식 train/validation split이 없다. 따라서 원본을 그대로 쓰는 frozen external evaluation과 일부 case로 threshold나 verifier를 조정하는 adaptation experiment를 구분해야 한다.

Probe router가 직접 다루는 failure는 주로 다음 두 가지다.

- 필요한 tool을 건너뛰는 Tool-Skip
- 불필요한 tool을 호출하는 Unnecessary-Tool-Use

Tool 결과를 무시하는 Result-Ignore와 결과에 없는 내용을 만드는 Output-Fabrication은 호출 이후 문제이므로 verifier 또는 fallback 같은 별도 mechanism이 필요하다.

근거: [ToolFailBench arXiv paper](https://arxiv.org/abs/2607.04686).

## 15. Reproduction scope

Phase 0의 논문·공식 코드·local hardware 분석을 바탕으로 다음 경계를 정했다. Runtime 가능 여부는 Phase 1 smoke test에서 실제로 확인한다. 상세 조건은 [`OFFICIAL_CODE_ANALYSIS.md`](OFFICIAL_CODE_ANALYSIS.md)를 따른다.

| 구분 | 이 프로젝트에서의 의미 |
|---|---|
| Reference execution | 공식 repository를 고정 SHA로 실행해 baseline과 sklearn probe behavior 확인 |
| Paper-style reproduction | Model별 no-tool label, all-layer last-token feature, sklearn logistic probe, Probe&Prefill 재현 |
| Partial reproduction | 한 개의 현실적인 소형 model과 일부 environment로 먼저 end-to-end 검증 |
| Independent reimplementation | Dataset adapter, hidden-state wrapper, PyTorch linear probe와 training loop, metric, eval harness 직접 구현 |
| Extension | Validation split, calibration, hard router, LangGraph, ToolFailBench, verifier/fallback, latency/token/cost 분석 |

PyTorch probe가 sklearn reference와 수치적으로 같은 문제를 학습하는지 먼저 비교한 뒤 architecture extension을 진행한다.

## 16. Input and output definitions

| 단계 | 입력 | 출력 |
|---|---|---|
| Dataset | 공개 task row | instruction, tool schema, parameters, expected answer |
| Label generation | task + target model + no-tool policy | model-specific `y∈{0,1}`와 failure reason |
| Feature extraction | task + feature-extraction prompt + model revision | last-input-token all-layer feature |
| Probe training | train feature + label | scaler, weight, bias, training metadata |
| Probe inference | feature | raw logit, temperature-scaled score `p` |
| Decision | score + threshold | direct 또는 tool steering |
| Agent execution | task + steering + tools | trajectory, final answer, tool calls |
| Evaluation | trajectory + expected answer | accuracy, calls, routing 및 reliability metrics |

## 17. Phase 0 진행 상태

- [x] 정확한 논문과 공식 source 식별
- [x] 핵심 problem과 research questions 정리
- [x] Paper pipeline diagram 작성
- [x] Dataset 규모와 공개 schema 확인
- [x] 원 논문의 baseline과 probe 차이 설명
- [x] Input/output 초안 작성
- [x] 계획서와 원 논문의 차이 식별
- [x] 공식 code를 고정 SHA에서 파일별로 정밀 분석
- [x] Reference로 재사용할 부분과 독립 재구현할 부분 최종 확정
- [x] Model·hardware 제약을 반영한 최초 smoke 범위 확정
- [x] Phase 1 smoke-test 계획 작성

## 18. Primary sources

- [arXiv v2 metadata](https://arxiv.org/abs/2605.09252v2)
- [arXiv v2 HTML](https://arxiv.org/html/2605.09252v2)
- [Official project page](https://lilywenglab.github.io/when2tool/)
- [Official code repository at analyzed SHA](https://github.com/Trustworthy-ML-Lab/when2tool/tree/66f100089d1f3f7e7f2acee279c4dbf6e7ae5e2c)
- [Official When2Tool dataset at analyzed revision](https://huggingface.co/datasets/cesun/When2Tool/tree/4a6d05f2ac8fc366c9fe5760c395ebe0f0320537)
- [ToolFailBench paper](https://arxiv.org/abs/2607.04686)
