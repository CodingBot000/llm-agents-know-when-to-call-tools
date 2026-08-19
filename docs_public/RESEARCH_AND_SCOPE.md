# Research question and reproduction scope

## 1. Primary source

- Paper: **LLM Agents Already Know When to Call Tools — Even Without Reasoning**
- Benchmark: **When2Tool**
- Intervention described by the paper: **Probe&Prefill**
- Paper: [arXiv:2605.09252v2](https://arxiv.org/abs/2605.09252v2)
- Project page: [When2Tool](https://lilywenglab.github.io/when2tool/)

`When2Tool`은 논문 제목이 아니라 benchmark 이름이다. 이 프로젝트는 논문의 모든 runtime을 그대로 복제하지 않고 핵심 가설을
독립적으로 구현·검증한다.

## 2. Problem

Tool-enabled LLM Agent에는 두 종류의 routing error가 있다.

- **False positive:** 직접 답할 수 있는데 tool을 호출한다.
- **False negative:** tool이 필요한데 직접 답하려 한다.

False positive는 latency와 비용을 늘리고, false negative는 task failure를 만든다. 핵심 질문은 model이 이 필요성을 내부적으로
구분하지 못하는지, 아니면 구분 가능한 정보를 실제 행동으로 옮기지 못하는지 분리하는 것이다.

## 3. Hypotheses

### H1 — Decodability

Generation 이전 hidden representation에 해당 model이 tool 없이 task를 해결할 수 있는지와 관련된 신호가 존재한다.

### H2 — Linear accessibility

이 신호는 복잡한 별도 model이 아니라 linear classifier로도 읽을 수 있다.

### H3 — Knowing–doing gap

Hidden state에서 읽을 수 있는 신호와 실제 Agent의 tool-calling 행동은 일치하지 않을 수 있다.

### H4 — Reliability is layered

Good routing signal, successful tool execution, tool-result usage와 valid final answer는 서로 다른 계층이며 독립적으로 실패할 수 있다.

## 4. Tool-necessity label

When2Tool의 tool necessity는 task의 영구 속성이 아니다. 특정 model·prompt·decoding·parser 조건에서 tool 없이 답했을 때:

```text
correct without tool  → label 0
incorrect without tool → label 1
unresolved output      → null
```

따라서 label은 model-adaptive하다. Model revision이나 generation protocol이 바뀌면 label도 바뀔 수 있다.

## 5. Scope classification

| Scope | This project |
|---|---|
| Paper and official-code analysis | 완료 |
| Independent Qwen3-1.7B label/hidden-state materialization | 완료 |
| Train-only linear probe and one-shot test | 완료 |
| Native/prompt/probe routing comparison | 완료 |
| Threshold and cost trade-off | 완료 |
| LangGraph workflow and bounded tools | 완료 |
| Multi-step and ToolFailBench validation | 완료 |
| Reliability/failure analysis | 완료 |
| Exact official vLLM/BF16/tensor-parallel multi-model grid | 미수행 |
| Paper-reported Probe&Prefill generation intervention | exact reproduction 미수행 |

따라서 결과는 **independent local reproduction and extension**으로 표현한다. Paper의 official result를 그대로 재현했다고 주장하지
않는다.

## 6. Success criterion

목표는 논문 숫자를 억지로 일치시키거나 SOTA를 주장하는 것이 아니다.

성공 기준은 다음과 같다.

- Source/model/protocol을 고정하고 결과를 재검증할 수 있는가?
- Split leakage 없이 probe를 학습·평가했는가?
- 서로 다른 denominator와 scientific role을 구분했는가?
- 부정적 결과와 실패한 attempt를 보존했는가?
- 결과가 낮더라도 원인과 한계를 설명할 수 있는가?
