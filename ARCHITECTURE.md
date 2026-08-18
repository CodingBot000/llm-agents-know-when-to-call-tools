# Architecture and evidence flow

## 한 문장 구조

고정 source에서 model-specific label과 all-layer hidden feature를 만들고, train-only linear probe를 one-shot test와 routing policy에
적용하되, 각 numerical stage 앞에는 immutable contract·durable marker·no-retry boundary를 둔다.

```mermaid
flowchart LR
    A["Fixed dataset revisions"] --> B["No-tool label materialization"]
    A --> C["Neutral-prompt hidden features"]
    B --> D["Compact labels + readiness"]
    C --> D
    D --> E["Train-only scaler + six L2 candidates"]
    E --> F["Frozen candidate 4 / C=0.0001"]
    F --> G["One-shot official test"]
    F --> H["Validation and routing pilots"]
    F --> I["Multi-step transfer"]
    F --> J["ToolFailBench holdout"]
    F --> M["BFCL confirmation"]
    G --> K["Raw-free committed evidence"]
    H --> K
    I --> K
    J --> K
    M --> K
    K --> L["10-source unified catalog v2"]
    L --> N["Preregistered cross-benchmark descriptive decomposition"]
    N --> O["Corrected verification + raw-free evidence"]
```

## Code responsibilities

| Namespace | 책임 |
|---|---|
| `datasets` | fixed revision, strict decode, split/source identity |
| `models` | verified Qwen load, generation, hidden extraction, probe application |
| `evaluation` | contracts, metrics, evidence validation, reports, catalog |
| `agent` | routing decision, bounded tool action, LangGraph orchestration |
| `observability` | Resource snapshot과 local agent-trace schema/privacy validation |
| `scripts` | fixed command surface, confirmations, stdlib-first environment gates |

## Artifact state machine

수치 실행은 단순히 output file을 덮어쓰지 않는다.

```mermaid
stateDiagram-v2
    [*] --> Absent
    Absent --> Armed: marker fsync before first defining operation
    Armed --> Candidate: payload fsync + strict verify
    Armed --> TerminalFailure: warning / crash / validation failure
    Candidate --> Final: exclusive directory publish + parent fsync
    Final --> Complete: raw-free evidence published last
    Final --> EvidenceRecovery: crash window, no fit/generation replay
    EvidenceRecovery --> Complete
    TerminalFailure --> [*]: same version retry forbidden
    Complete --> [*]: immutable verify / strict replay
```

핵심 규칙은 다음과 같다.

- Marker 뒤 warning/crash는 candidate를 보존하고 같은 version 재시도를 막는다.
- Existing distinct bytes와 symlink/path escape를 덮어쓰지 않는다.
- Final-only crash window는 numerical work를 다시 하지 않고 evidence만 복구한다.
- Structural verify와 saved-parameter strict replay를 구분한다.
- 실패 원인을 바꾸려면 기존 marker를 삭제하지 않고 새 versioned contract를 먼저 만든다.

## Environment isolation

```text
root                 Transformers / Torch / MPS materialization
environments/probe   sklearn 1.9 + NumPy 2.2.6, preserved failed v1
environments/probe_v2
                     same graph, NumPy 2.3.1 only scientific runtime delta
environments/workflow
                     LangGraph orchestration replay
```

NumPy 2.2.6 + Apple Accelerate warning을 무시하지 않았다. 별도 diagnostic에서 scikit-learn matrix multiplication site를
포착한 뒤, NumPy 2.3.1만 바꾼 v2 계약을 성능 관찰 전에 고정했다. V1 marker와 failure evidence는 계속 남아 있다.

## Data and privacy boundary

Tracked:

- contract/config
- aggregate result/evidence
- file/semantic hashes, counts, runtime identity
- deterministic Markdown/JSON reports

Local ignored:

- raw source cache
- model outputs
- per-row IDs/predictions
- hidden tensors and Safetensors checkpoints

Raw-free는 “아무 데이터도 없다”는 뜻이 아니라, 공개 검증에 필요한 aggregate와 provenance만 Git에 남긴다는 뜻이다.

Agent trace는 이 일반 경계를 더 엄격하게 적용한다. `query`, `task_id`, `trace_id`, `tool_result`가 들어 있는 per-trace record는
`experiments/local/phase13/agent_traces_v1/` 아래에만 둘 수 있고 Git에 추적하지 않는다. Tracked artifact가 나중에 필요해도
count, latency aggregate, hash만 허용한다. Contract commit에서는 저장 규칙만 먼저 고정했고, 그 descendant에서 local
validator/persistence를 구현했다. 실제 agent run의 production trace는 아직 쓰지 않았다.

## Evaluation boundary

[`scripts/evaluate.py`](scripts/evaluate.py)는 immutable v1의 9개 committed result를, additive
[`scripts/evaluate_v2.py`](scripts/evaluate_v2.py)는 BFCL을 포함한 10개 result를 source-specific adapter로 읽는다. Metric
이름을 통일하지만 population과 scientific role을 함께 보존하고 cross-population leaderboard를 만들지 않는다.
사전등록된 `build_cross_benchmark_divergence_analysis.py`도 두 aggregate를 합치지 않고 source별 same-row·direct/tool·native
subgroup·band contribution만 결정적으로 분해한다. 자세한 숫자는 [EXPERIMENTS.md](EXPERIMENTS.md), failure mechanism은
[FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md)에 있다.

최초 divergence verifier의 mapping-order 오류는 원 result을 다시 만들지 않고 additive v2 verifier로 격리했다. V2는
exact mapping key set·per-key SHA·stored Git tree/blob/ancestry를 검증한 뒤에만 기존 계산·Markdown renderer를 그대로
replay하며, durable marker 이후 실패는 같은 version retry를 막고 성공 report에는 metric 값을 복제하지 않는다. Clean
committed runner에서 corrected replay를 정확히 한 번 수행한 뒤 structural verify와 strict replay가 모두 PASS했으며, 성공
evidence는 보존 result hash와 verifier execution provenance만 담는다.

## Phase 12 ablation boundary

다음 layer ablation은 새 hidden feature를 만들지 않는다. 기존 `[900,29,2048]` artifact에서 tuple index `14`와 `28`만
선택해 각자 train-only scaler와 fixed linear classifier를 fit하도록 계약했다. All-layer candidate 4는 관찰된 reference로만
사용하고 다시 fit하지 않는다. 이 분리는 representation 차이만 보려는 통제이며, validation 결과로 production representation을
고르거나 official test를 다시 여는 권한을 주지 않는다. Numerical runner는 두 representation만 순서대로 실행하고 각각의
scaler·classifier state 8개씩, 총 16 tensor를 Safetensors에 저장한다. Production transaction은 marker를 source tensor decode
전에 내구화하며 candidate/final/evidence를 순서대로 no-clobber 게시한다. Final bundle만 남은 중단은 fit·score 없이 evidence만
복구하고, structural verify와 saved-parameter strict replay를 분리한다. Runner 합성 검증 뒤 production one-shot도 한 번
호출됐다. Numeric fit·candidate strict replay·final directory publish 뒤 structural verifier가 Git commit
SHA-1을 SHA-256 형식으로 검사해 evidence 전에 fail-closed됐다. 따라서 final 3파일은 수정 없이 보존하고 기존 production
command 재실행을 금지했다. Hash algorithm 구분만 허용하는 additive verifier/recovery v2 계약을 recovery 구현보다 먼저
고정했다. 이 v2 계약은 Git commit/tree에만 SHA-1/40hex를 쓰고 content·semantic에는
기존 SHA-256/64hex를 유지한다. Recovery는 별도 two-file local transaction으로 provenance를 남기고 tracked result evidence를
마지막에 게시하지만, original final bundle과 source tensor를 수정·load하지 않고 fit·score도 다시 계산하지 않는다.
Contract verifier는 authoring HEAD 자체가 아니라 failure commit ancestry와 contract commit의 preregistration Git blob을
검사하므로 후속 clean recovery runner commit에서도 같은 contract bytes를 검증할 수 있다.

Recovery runner는 original `run`을 import해 호출하지 않고 preserved bundle의 structural API와 saved checkpoint replay API만
사용한다. 별도 marker가 fsync되기 전에는 report metric object를 순회하지 않으며, recovery 동안 source feature tensor와 fit/
score 경로는 열지 않는다. Recovery final은 marker/report 두 파일뿐이고 aggregate-only tracked evidence를 마지막에
hard-link no-clobber로 게시한다. Failure evidence가 기록한 result-evidence 부재는 immutable failure commit의 역사적 사실이지
영구 current-state 조건이 아니다. 따라서 정상 evidence 게시 뒤에도 failure/contract blob과 original 세 파일을 계속
검증할 수 있다. Synthetic transaction에서 marker-before-read, original hash·inode·mtime 불변, crash/no-retry,
final-only evidence 복구와 post-recovery no-fit strict replay를 확인했다. Clean runner commit에서 production recovery를 정확히
한 번 실행한 뒤 structural verify와 saved-parameter strict replay가 모두 PASS했다. Recovery 중 source tensor·fit·rescore는
0회였고 strict replay에서만 source tensor와 saved-parameter rescore를 read-only로 수행했다. Result evidence는 recovery 전
상태를 정직하게 `structurally_recovered`/post-recovery replay required로 기록하며, 그 뒤 별도 strict-replay PASS를 문서와
result commit에 결속한다.

## Phase 13 agent-trace boundary

[`configs/observability/agent_trace.v1.json`](configs/observability/agent_trace.v1.json)은 roadmap의 최소 12개 필드와
`schema_version`을 exact key set으로 고정한다. `direct` route는 tool·latency·result가 모두 null이어야 하고, `tool` route는
non-empty tool, finite non-negative latency, object result를 요구한다. Integer field에서 bool을 허용하지 않고 NaN/Infinity,
unknown enum, credential-like nested key를 거부하도록 사전등록했다.

Contract author/verify는 standard-library-only이며 기존 local trace를 읽거나 agent/model/tool/metric을 실행하지 않는다.
그 contract commit의 descendant에서 runtime serializer/validator를 저장소 밖 synthetic fixture로 구현했다. Strict load 뒤
`0700` local root와 `0600` candidate를 쓰고 fsync한 다음 hard-link no-clobber로 final을 게시한다. Publish 실패나 stale
candidate는 삭제하지 않아 같은 ID retry를 차단하고, final verify는 candidate 부재·private permission·exact pretty bytes·
filename/content ID 일치를 요구한다. CLI summary에는 trace ID, query, tool result 같은 sensitive value를 넣지 않는다.
Langfuse/LangSmith/MLflow/W&B 같은 외부 backend는 선택 사항으로 남기고 network dependency를 만들지 않는다.

Workflow integration도 runtime core에 바로 넣지 않는다. 별도 adapter contract가 caller-owned 15-field event를 기존 13-field
trace로 변환하는 규칙을 고정한다. Caller가 trace ID, monotonic nanosecond timestamp, input/output token count를 제공하고 adapter는
tool latency와 total token만 결정적으로 유도한다. Adapter는 agent/workflow module, clock, UUID, filesystem을 import하거나
호출하지 않는다. 따라서 workflow 실행, trace validation, local persistence의 책임이 서로 분리된다. 실제 adapter file과
production trace는 contract commit 뒤 별도 단계다. Contract descendant의 runtime adapter는 exact event를 새 dict로 옮기고
latency/token만 계산한 뒤 base validator와 canonical round-trip을 사용한다. 저장소 밖 synthetic integration에서 direct/tool/
abstain output을 기존 private store에 연결했지만 adapter 자체와 production namespace는 write하지 않았다.

기존 CountingEnv replay result에는 query·실제 probability·monotonic timestamp·input/output token이 없다. 이 결손값을 사후에
발명해 production trace로 표시하지 않는다. Past evidence는 immutable하게 유지하고, workflow-specific binding은 필요한 field를
실행 중 capture하는 새 run contract와 새 namespace에서만 수행한다.

첫 binding은 performance와 분리한 세 synthetic path integration proof다. Contract는 `validate_input → route → direct/tool →
fallback → adapt_trace → store_trace → finalize` node 의미와 bounded pure tool, monotonic latency, marker-before-operation,
same-version no-retry를 runner 구현 전에 고정한다. Tracked evidence에는 query/task/trace ID/tool result를 넣지 않는다.

Root environment에는 LangGraph가 없으므로 첫 runner import는 operation 전에 실패했다. V1은 immutable하게 남기고 V2가 existing
`environments/workflow` Python/LangGraph/lock과 `tests/workflow/` execution만 추가로 anchor한다. Graph behavior와 세 case policy는
바꾸지 않는다.

V2 runner는 graph가 adapter와 store를 explicit dependency로 받으며, local marker를 먼저 fsync한 뒤 세 path를 실행한다. Synthetic
transaction에서 result/evidence/trace no-clobber와 strict replay를 확인했지만 production state는 아직 `start`다.

Clean runner에서 one-shot을 실행해 direct 1, tool 2, controlled abstain 1과 private trace 3개를 게시했다. Structural verify와
pure-tool strict replay가 PASS했으며 이 결과는 graph wiring proof이지 task performance estimate가 아니다.

후속 live pilot은 Phase7 frozen probability를 sequential route에 적용하고 Calculator expression만 bounded AST로 실제 실행한다.
Source expected step은 verifier 전용이며 tool output source가 아니다. Direct route는 terminal skip이고 later step은 실행·trace하지 않는다.
Assigned denominator는 task 3, step 9로 결과 전 고정했다.

Runner는 marker를 먼저 fsync한 뒤 source/tensor loader를 호출한다. Graph는 route→direct terminal 또는 tool→advance loop를 최대
3 step 실행하고 attempted step마다 adapter/store를 호출한다. Synthetic suite에서 loader-before-marker와 same-version retry가
차단됨을 확인했다.

Production pilot은 attempted-step trace 5개를 저장했다. Actual tool output 2개는 모두 verifier를 통과했지만 route가 easy step 1,
medium/hard step 2에서 direct로 바뀌어 later node/trace가 생성되지 않았다. Structural verify와 frozen-value/tool strict replay가
동일 aggregate를 재현했다.

## Phase 14 portable Docker boundary

Docker image는 production MPS/GPU experiment나 ignored artifact를 재실행하지 않고 clean tracked source의 portable verification만
Linux CPU에서 수행한다. Python과 uv image는 multi-platform manifest digest로, `procps` direct package와 Python dependency는
version/committed lock으로 고정했다. Dependency install에는 network가 필요하지만 build의 마지막 verification과 runtime default
command는 각각 network-none portable `164` tests를 실행한다. Container는 `65532:65532` non-root user다.

최초 scaffold의 부모 whitelist는 child 전체를 다시 차단하지 않아 context가 최소 `3.86 GB`까지 증가했고 build를 중단했다.
별도 correction commit에서 `data`, `experiments`, `models`의 child를 다시 제외한 뒤 허용 subtree만 재허용했다. Exact clean
correction source에서 context는 `8.58 MB`, build/runtime checks는 각각 `164/164` PASS했다. Local image digest는
`sha256:04d8d91d…`이며, forbidden local path 9개가 image에 없음을 별도 audit했다. 이 관찰은 local `linux/arm64` 한 건으로,
multi-platform publish나 hosted runner 성공을 뜻하지 않는다.

## 현재 범위 밖

- 공식 vLLM/BF16/tensor-parallel pipeline의 exact runtime reproduction
- 논문 Probe&Prefill downstream generation grid의 six-model/three-seed reproduction
- Phase 12 model-size 또는 probe-architecture ablation의 새 production result
- Multi-step live tool execution success
- ToolFailBench Result-Ignore/Output-Fabrication 최종 answer-quality evaluation
- Phase 13 agent-trace의 workflow-specific binding과 production trace 관찰
- Pinned Docker image의 multi-platform publish와 hosted CI의 실제 성공 관찰
