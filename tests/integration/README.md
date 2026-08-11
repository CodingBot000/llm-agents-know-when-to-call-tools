# Integration Tests

여러 컴포넌트를 실제 흐름으로 연결하는 테스트를 둘 위치다.

현재는 다음 경계를 검증한다.

- Phase 7 multi-step feature/score CLI의 offline·exclusive-confirm gate, numeric import 전 probe-v2 환경 검사, 실제 수행 여부를 반영한 machine-readable summary

- synthetic Parquet으로 When2Tool strict decode와 12개 선택 pipeline
- synthetic tokenizer와 synthetic 입력을 이용한 deterministic tokenization 규칙
- 실제 weight 대신 tiny synthetic Qwen3를 이용한 CPU full-forward 연결성
- Tiny synthetic Qwen3와 scripted tokenizer를 이용한 greedy label-generation 연결성, tool 실행 0과 raw-output 비저장 경계
- Tiny synthetic Qwen3 base transformer를 이용한 last-input hidden-state 추출, LM head·logits·cache 배제와 failure cleanup
- Synthetic 900행을 이용한 label-blind probe split prepare→verify, stale/corrupt artifact와 atomic replace failure 경계
- Calculator·Hash synthetic task와 tiny Qwen3를 이용한 materialization label/feature runtime, task별 schema·token/source join과 cleanup 경계. 15개 environment schema 전체 coverage는 network-free unit test가 담당한다.
- Probe CLI의 standard-library-first 환경 검사, offline/confirm gate, 네 command의 비중첩 dispatch, synthetic train→strict-resume에서 추가 fit 0회인 경계. 실제 sklearn transaction 연결 test는 `environments/probe`에서만 실행한다.
- Warning diagnostic CLI의 standard-library-first 환경 검사, offline/confirm gate, 세 command의 비중첩 dispatch와 production numeric API가 환경 검사 전 import되지 않는 경계. 실제 900행 diagnostic run은 integration test에서 실행하지 않는다.
- Linear-probe v2 CLI의 standard-library-first 환경 검사, exact six-command dispatch, offline과 서로 배타적인 preflight/training confirmation, path·official-test surface 부재, completed skip의 fit/prediction/metric 0 보고 경계. Production preflight나 900행 training은 integration test에서 실행하지 않는다.
- Official-test HTTP preflight CLI의 standard-library-first 환경 검사, exact three-command dispatch, `HF_HUB_DISABLE_XET=1` import-before gate, offline/online confirmation 분리와 action-aware no-network summary 경계. Production Hub import, metadata/download, Parquet/row read는 integration test에서 실행하지 않는다.
- Official-test source-index v2 CLI의 standard-library-first import, `verify-input`/`index`/`verify` 세 command와 exclusive confirmation, path override 부재, action-aware row-access summary를 검증한다. Core의 row·persistence 검증은 저장소와 분리된 6행 synthetic Parquet에서만 실행하며 production 2,250행 source는 열지 않는다.
- Official-test materialization v2 CLI의 exact six-command/offline/exclusive-confirm 경계와 action-aware no-model/no-label/no-feature/no-metric `verify-input` summary를 검증한다. Core는 저장소 밖 2행 synthetic fixture로 preflight→label→feature→readiness 전체 transaction, marker-before-operation, warning/crash no-retry, no-clobber, symlink·raw-evidence 거부와 completed no-op을 검증하며 production Qwen campaign은 실행하지 않는다.
- Prompt-router CLI의 offline/confirmation gate가 core import보다 먼저 적용되고 `verify-input`/`run`/`verify` dispatch가 겹치지 않으며, read-only summary가 generation·metric 0회를 사실대로 보고하는지 검증한다. Production model generation은 integration test에서 실행하지 않는다.
- Counting routing pilot CLI의 offline/confirmation gate와 `verify-input`/`run`/`verify`/`strict-replay` dispatch, path override 부재, action-aware summary를 검증한다. Transaction은 저장소 밖 synthetic Counting task와 fake action factory만 사용하며 production Qwen generation·tool execution·task-success metric은 실행하지 않는다.
- ToolFailBench routing pilot CLI의 six-command offline dispatch, materialization/evaluation confirmation 분리, standard-library-first lazy import와 action-aware summary를 검증한다. Core unit test는 strict parser, null 포함 denominator, marker/no-retry, symlink/no-clobber와 raw-free evidence 경계를 작은 synthetic 값으로만 확인하며 production 40행 generation·feature·metric은 실행하지 않는다.
- ToolFailBench materialization recovery v2 CLI의 offline/exclusive-confirm dispatch와 action-aware no-generation/no-metric summary를 검증한다. Core fixture는 저장소 밖에서 marker-before-operation, crash candidate 보존, orphan/no-clobber/state matrix만 실행하며 production v1 candidate를 읽거나 recovery output을 만들지 않는다.
- ToolFailBench recovered evaluation v2 CLI의 offline/exclusive-confirm gate와 `verify-input`/`evaluate`/`verify`/`strict-replay` 비중첩 dispatch를 검증한다. Unit test는 disjoint output namespace, marker의 pre-numeric boundary, inherited null-denominator metric algebra와 provenance schema를 확인하며 production checkpoint·feature tensor prediction과 40행 metric은 실행하지 않는다.
- ToolFailBench routing-pilot report CLI는 committed raw-free evidence에서 이미 계산된 aggregate만 deterministic Markdown으로 build·verify하고, 새 prediction·metric·model·tool operation을 수행하지 않는지 확인한다.
- ToolFailBench risk-aware holdout CLI는 6개 fixed offline command, materialization/evaluation exclusive confirmation, standard-library-first lazy import와 action-aware summary를 검증한다. Core unit test는 20-shard plan, inclusive 0.2/0.8 policy, prompt-null fail-safe, 4:1 cost/null denominator, durable marker/no-retry/no-clobber, synthetic Safetensors shard publish와 report metric replay만 실행하며 production 959행 generation·feature·prediction·metric은 실행하지 않는다.
- ToolFailBench risk-aware holdout report CLI는 committed raw-free aggregate를 결정적 Markdown으로 build·verify하며 새 prediction·metric·model/tool operation과 policy/winner 선택을 수행하지 않는지 확인한다.
- ToolFailBench failure-analysis CLI는 tracked raw-free categorical analysis와 Markdown을 offline read-only로 verify하고, verify 경로에서 local row read·descriptive recomputation·policy selection이 없는지 확인한다.
- BFCL confirmation-source CLI는 standard-library-first lazy import, offline `verify-input`/`verify`와 유일한 online `index-source --confirm-source-access`의 비중첩 dispatch, action-aware source/row/network summary를 검증한다. Core unit tests는 repository 밖 9행 JSONL fixture만 사용해 marker-before-body, ID-hash selection, warning/crash no-retry, symlink/no-clobber, raw-free evidence와 body-blind light state inspection을 검증하며 production BFCL blob은 열지 않는다.
- BFCL failure-aware confirmation CLI는 fixed six-command offline dispatch, materialization/evaluation exclusive confirmation,
  standard-library-first lazy import와 action-aware summary를 검증한다. Core unit test는 9-shard plan, inclusive
  `0.2/0.8` policy, prompt-null fail-safe, null 포함 4:1 cost, durable marker/no-retry, synthetic Safetensors pair publish와
  479행 synthetic report algebra만 확인하며 production BFCL generation·feature·prediction·metric은 실행하지 않는다.
- Unified evaluation CLI는 9개 fixed source를 list/verify하고 source-specific population·scientific role을 uniform schema로 보존하며 metric/model/tool 재실행이나 cross-population winner 선택을 하지 않는지 확인한다.
- Resource observer CLI는 RSS·VSZ·peak·physical memory의 byte 단위와 offline 경계를 확인하며 과거 99GB 원인을 소급 확정하지 않는다. Project check CLI는 clean-checkout portable list와 local-artifact full 경계를 분리한다.
- Counting threshold sweep CLI의 probe_v2 환경 gate와 `verify-input`/`sweep`/`verify`/`strict-replay` dispatch, exclusive confirmation과 path override 부재를 검증한다. Numeric core는 synthetic probability만 사용하며 production checkpoint·feature prediction replay와 threshold metric은 실행하지 않는다.
- Counting LangGraph workflow CLI의 offline/confirmation gate, `verify-input`/`run`/`verify`/`strict-replay` 비중첩 dispatch, path override 부재와 action-aware graph/metric summary를 검증한다. 실제 graph·persistence는 별도 `environments/workflow`의 저장소 밖 synthetic fixture에서만 실행하고 production 55행은 runner test에서 invoke하지 않는다.
- Counting workflow result verifier v2 CLI는 offline gate와 structural `verify`/graph `strict-replay` dispatch가 겹치지 않는지 확인한다. Adapter unit test는 fresh read-only provenance가 아니라 immutable report에 저장된 execution provenance를 context에 결속하는지 검증한다.
- Counting workflow report CLI는 offline gate가 report module import보다 먼저 적용되는지 검증한다. Unit test는 committed evidence hash·fixed counts와 deterministic Mermaid/Markdown bytes를 확인한다.
- Phase 12 layer-ablation recovery v2 CLI는 standard-library-first import, offline/exclusive-confirm gate와 metadata-only `verify-input` summary를 검증한다. Core transaction은 저장소 밖 synthetic final만 사용해 SHA-1/SHA-256 분리, marker-before-metric-read, original hash·inode·mtime 불변, source/fit/rescore 0회, crash/no-retry, final-only evidence 복구, raw-free evidence와 no-fit strict replay를 확인하며 production recovery는 실행하지 않는다.
- Phase 13 agent-trace contract CLI는 offline gate가 core import보다 먼저 적용되고 standard-library-only verify가 기존 local trace, agent/model, tool, metric, production trace를 모두 0회로 보고하는지 확인한다. Runtime trace serializer/adapter는 사전등록 단계에 존재하지 않는다.
- Phase 13 agent-trace runtime CLI는 offline/explicit-store-confirm/trace-ID gate, stdin strict validation, raw/sensitive summary 비노출과 sanitized OS error를 확인한다. Store/verify 연결은 저장소 밖 synthetic root만 사용해 private permission, no-clobber, partial candidate retry block을 검증하며 production trace나 실제 agent/tool을 실행하지 않는다.

고정 Qwen tokenizer·실제 upstream 입력, 3.8 GiB가 넘는 weight download와 MPS 실행은 기본 test suite에서 제외하고 opt-in CLI smoke로 분리한다. Integration fixture는 upstream row 원문을 복사하지 않으며 network를 사용하지 않는다. Label generation에서는 hidden state를 반환하지 않는다고 검사하고, hidden-state extraction에서는 내부 base model만 호출해 logits·generation을 만들지 않는다고 검사한다.
