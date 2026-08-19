# System design

## 1. End-to-end flow

```mermaid
flowchart LR
    A["Pinned dataset revision"] --> B["Behavioral no-tool labels"]
    A --> C["Neutral-prompt hidden states"]
    B --> D["Leakage-free split"]
    C --> D
    D --> E["Train-only linear probe"]
    E --> F["Frozen probability and threshold"]
    F --> G["Direct or tool route"]
    G --> H["Bounded tool execution"]
    H --> I["Verifier / fallback / final answer"]
    G --> J["Raw-free evaluation evidence"]
    I --> J
```

## 2. Module boundaries

| Namespace | Responsibility |
|---|---|
| `datasets` | Fixed revision, strict decode, split and source identity |
| `models` | Verified model load, generation, hidden extraction, probe application |
| `evaluation` | Contracts, metrics, evidence verification, reports, catalog |
| `agent` | Routing decisions, bounded tools, LangGraph orchestration |
| `observability` | Resource snapshots and private Agent trace validation |
| `scripts` | Fixed CLI surfaces, confirmations and environment gates |

이 구조는 하나의 Python package 안에서 책임과 검증 경계를 나눈 **modular monolith**다. 각 module을 별도 service로 배포하는
microservice 구조는 아니다.

## 3. Representation and probe

- Model: pinned Qwen3-1.7B snapshot
- Runtime: Apple Silicon MPS, FP16, eager attention
- Representation: final input token의 29 layers × 2,048 dimensions
- Classifier: train-only scaled L2 logistic regression
- Candidate selection: validation only
- Official-test application: frozen selected candidate, no refit

Feature prompt와 behavioral-label prompt를 분리해 label-generation behavior가 feature input에 직접 섞이지 않도록 했다.

## 4. Routing and workflow

Routing policy는 probability와 fixed threshold로 direct/tool을 결정한다. LangGraph integration은 다음 경로를 분리한다.

```text
validate → route → direct → finalize
                 ↘ tool → verifier → finalize
                           ↘ fallback/abstain
```

Later experiments add attempted-step traces, actual bounded arithmetic tools, terminal tool-skip semantics와 final-answer diagnostics. 이
추가 실험은 frozen policy를 사후 튜닝하지 않는다.

## 5. Artifact state machine

Numerical stages는 output을 단순 overwrite하지 않는다.

```mermaid
stateDiagram-v2
    [*] --> Absent
    Absent --> Armed: durable marker before defining operation
    Armed --> Candidate: write and strict verification
    Armed --> TerminalFailure: warning or crash
    Candidate --> Final: exclusive no-clobber publish
    Final --> Complete: evidence published last
    Final --> EvidenceRecovery: numerical work is not repeated
    TerminalFailure --> [*]: same version retry forbidden
    Complete --> [*]: structural verify / strict replay
```

핵심 규칙:

- Marker 뒤 warning/crash는 같은 version의 자동 재시도를 막는다.
- Existing distinct bytes를 덮어쓰지 않는다.
- Structural verification과 numerical strict replay를 구분한다.
- Correction은 기존 artifact를 지우지 않고 새 versioned contract로 만든다.

## 6. Environment isolation

Root, probe, workflow와 live-multistep dependency는 각각 별도 lock으로 고정했다. 특정 실험의 dependency correction이 과거 artifact
provenance를 바꾸지 않도록 하기 위함이다.

## 7. Observability boundary

Per-trace query, task identity와 tool result는 local-only다. Public evidence에는 counts, latency aggregate와 hashes만 남긴다.
Trace adapter는 Agent/Workflow를 import하지 않고 caller-provided event를 strict 13-field trace로 변환한다.
