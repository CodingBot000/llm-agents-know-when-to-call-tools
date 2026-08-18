# Agent Tool Reliability

LLM의 hidden state로 외부 도구가 필요한지를 예측하고, 그 판단을 실제 Agent routing에 적용해 신뢰성과 비용의 trade-off를 평가하는 연구 재현 프로젝트다.

## 현재 상태

**Phase 14 local Docker 완료 — corrected clean source의 build/runtime portable 164/164 PASS, hosted CI 미측정**

빠른 검토: [Portfolio](PORTFOLIO.md) · [Experiments](EXPERIMENTS.md) · [Architecture](ARCHITECTURE.md) ·
[Failure analysis](FAILURE_ANALYSIS.md) · [Observability](OBSERVABILITY.md) · [Docker](DOCKER.md) ·
[Unified catalog v2](experiments/evaluation/catalog.v2.md) ·
[BFCL confirmation report](experiments/external_validation/qwen3_1_7b_bfcl_failure_aware_confirmation.v1.md)

후속 독립 확인은 BFCL revision `61fc0608…`에서 content-blind하게 고정한 direct 239 + tool 240 = 479행을
사용한다. Model output 전에 BFCL tool-schema adapter, Qwen input representation, frozen probe/prompt/risk policy와
`(4*FN+FP)/assigned` metric을 별도 계약으로 사전등록했다. ToolFailBench 959행에서 risk-aware policy가 frozen
probe보다 나빴던 사실을 prior observation으로 숨기지 않았고, BFCL 결과를 보고 threshold·prompt·winner를 다시
고르는 것은 금지했다.

이 계약을 소비하는 fixed-path runner도 합성 입력으로 구현·검증했다. CLI는 `verify-input`, 확인이 필요한
`materialize`, `verify-materialization`, 확인이 필요한 `evaluate`, structural `verify`, saved-parameter
`strict-replay`의 여섯 command만 제공한다. Materialization은 9개 resumable shard에서 exact prompt-router
generation과 `[29,2048]` hidden feature만 만들고, raw-free manifest가 별도 commit되기 전에는 평가를 막는다.
평가는 frozen linear-probe v2 candidate 4를 fit/refit 없이 적용하고 사전등록한 null·4:1 cost만 계산한다.
Production materialization은 9/9 shard와 479/479 feature를 완료했고 모든 row가 finite/nonzero다. Prompt parser
aggregate는 direct 209, tool 257, null 13이며 이는 아직 target과 비교하지 않은 output coverage다. 첫 aggregate
manifest는 raw-key scanner 오탐으로 게시 전 중단됐지만, 과학 정책과 shard bytes를 바꾸지 않는 count-encoding 정정을
별도 commit한 뒤 manifest SHA `1dde2e79…`로 완료했다. 그 manifest를 commit한 clean descendant에서 frozen
candidate 4를 fit/refit 없이 정확히 한 번 적용했고 structural verify와 saved-parameter strict replay가 같은 479행
aggregate를 재현했다. Overall accuracy는 probe/prompt/risk-aware 순서로
`0.549060542797 / 0.847599164927 / 0.716075156576`, 사전등록한 4:1 cost는
`0.638830897704 / 0.327766179541 / 0.340292275574`였다. Risk-aware는 BFCL에서 frozen probe의 FN을 `30→9`로
줄여 probe보다 나았지만, prompt router보다 cost는 근소하게, accuracy는 뚜렷하게 나빴다. 이는 router·threshold·winner를
사후 선택하지 않은 고정 정책 결과이며, actual tool execution이나 BFCL answer correctness 평가는 아니다. Local report
SHA는 `456a33de…`, tracked raw-free evidence SHA는 `5fca7f3d…`다.
Committed evidence만 읽는 deterministic Markdown 보고서도 발행했다. Overall·same-row·probability-band·category·
routing-label aggregate와 해석 경계를 byte-for-byte 재현하며 output SHA는 `00d138ff…`이다. Builder는 source
evidence hash·semantic과 count/confusion/cost/pairwise/subgroup 대수를 fail-closed 검증하고 새 prediction·metric·fit·
tool operation 또는 policy/winner selection을 하지 않는다.

기존 9-source unified catalog v1은 bytes를 바꾸지 않고 보존했다. 새 catalog v2는 그 v1 전체와 BFCL evidence를 exact
hash로 검증해 열 번째 `one_shot_cross_benchmark_confirmation` entry를 추가한다. JSON/Markdown SHA-256은 각각
`231720bc…` / `91cd89a7…`이며, ToolFailBench와 BFCL의 상반된 risk-aware 효과를 하나의 winner ranking으로 합치거나
새 performance metric을 만들지 않는다.

그 방향 차이가 어디에 집중되는지 기술하기 위한 다음 단계도 결과 계산 전에 별도 계약으로 고정했다. 이 분석은 두 결과를
이미 본 `result-informed post-hoc exploratory analysis`이며 blind confirmation이나 causal test가 아니다. 입력은 두
committed raw-free evidence뿐이고, risk-aware-minus-probe / risk-aware-minus-prompt의 same-row turnover, direct/tool
기여, 각 benchmark 고유 subgroup 기여, uncertainty-band 구성만 계산한다. Population pooling, category 강제 정렬,
유의성·인과성 주장, 새 threshold·prompt·policy·winner 선택은 금지된다. Contract file SHA-256은 `7c9fbd7c…`이다.

그 계약만 소비하는 fixed analysis runner도 작은 합성 aggregate로 구현·검증했다. CLI는 offline `verify-input`, 명시적
`build --confirm-analysis`, deterministic `verify` 세 command뿐이다. Production build는 contract commit의 clean
descendant에서 committed runner source를 확인한 뒤에만 허용하며, q12 delta와 모든 pairwise/direct-tool/subgroup/band
reconciliation을 fail-closed 검증한다. Runner commit 전 테스트는 8행 합성 source 두 개만 사용했다.

Committed runner에서 production build를 정확히 한 번 실행해 raw-free JSON/Markdown은 생성됐지만, 직후 최초 독립
`verify`가 `stored execution value differs`로 fail-closed됐다. 원인은 canonical JSON이 source-file mapping key를
`scripts/...`→`src/...` 순서로 저장했는데 verifier가 같은 key set을 사전등록 tuple의 `src/...`→`scripts/...` 순서와
직접 비교한 데 있다. Git tree/blob 검증과 deterministic decomposition replay에는 도달하지 않았다. 따라서 두 result
파일은 SHA `8405053f…` / `20c71000…`로 수정 없이 보존하며, metric을 해석하거나 결과 주장을 수용하지 않는다. 이 상태와
원인은 raw-free failure evidence SHA `a922fd19…`로 별도 고정했다.

그 failure evidence를 predecessor로 하는 verifier-only correction v2도 corrected replay 전에 별도 계약으로 고정했다.
유일한 허용 변경은 stored source mapping을 order-sensitive tuple로 비교하지 않고 exact key set과 per-key SHA로 검증하는
것이다. Stored commit/tree/blob/ancestry, 원래 산술·reconciliation·Markdown renderer와 result bytes는 그대로 유지한다.
Corrected verify는 별도 committed runner에서 durable marker 뒤에만 실행할 수 있고, 성공 evidence가 생기기 전에는 result
claim을 수용하지 않는다. Contract SHA는 `520c001a…`이며 현재 corrected replay·metric 해석은 여전히 0회다.

그 계약만 소비하는 corrected verifier v2 runner도 production result을 열거나 replay하지 않은 상태에서 합성 입력으로
구현했다. CLI는 offline `verify-input`, 명시적 `verify-result --confirm-verification`, structural `verify`, read-only
`strict-replay` 네 command만 제공한다. 유일한 교정은 stored source mapping의 순서를 무시하고 exact key set과 각 SHA를
검증하는 것이며, marker-before-replay, crash/no-retry, final-only evidence 복구, no-clobber와 raw-free report/evidence
경계를 별도 namespace에서 검증했다. Runner commit 뒤 clean `verify-input`이 `start`를 확인하기 전까지 production
corrected replay와 result claim 수용은 계속 0회다.

Clean runner commit `a5cb8498…`에서 `verify-input`이 `start`를 확인한 뒤 corrected production replay를 정확히 한 번
실행했다. Exact mapping key/hash, stored Git commit/tree/blob/ancestry, 두 committed source aggregate, 기존 산술과
Markdown renderer가 모두 일치해 result claim을 수용했다. Structural verify와 별도 read-only strict replay도 PASS했고,
보존 JSON/Markdown SHA는 `8405053f…` / `20c71000…`, 새 raw-free evidence SHA는 `780967fa…`다. 최초 실행 실패와 v2
교정의 순서는 그대로 남아 있으며 result bytes를 다시 만들거나 수정하지 않았다.

검증된 descriptive 결과에서 risk-aware-minus-probe는 ToolFailBench에서 accuracy `-0.076120959333`, 4:1 cost/row
`+0.382690302398`로 악화된 반면 BFCL에서는 accuracy `+0.167014613779`, cost/row `-0.298538622129`로 개선됐다.
Risk-aware-minus-prompt도 두 benchmark에서 반대 방향이었다. 따라서 population을 합친 effect나 winner를 만들지 않고,
same-row turnover·direct/tool·source-native subgroup·band composition만 보고한다. Fresh-run CLI terminal summary가 durable
report/evidence의 `replay_performed=true`와 달리 replay를 `false`로 표시한 출력-only 결함은 별도 기록했으며, 저장 증거와
strict replay 결과에는 영향을 주지 않는다.

다음 substantive stage인 Phase 12는 실제 single-layer score를 보기 전에 validation-only layer ablation 계약부터
고정했다. 기존 all-layer candidate 4의 validation 결과는 이미 관찰한 reference임을 숨기지 않는다. 아직 점수화하지 않은
hidden-state tuple index `14`와 `28`만 각각 train 602행에 별도 `StandardScaler`와 fixed `C=0.0001`을 적용하고,
validation binary-valid 167행의 AUROC와 all-layer 대비 delta를 primary로 모두 보고한다. 29-layer sweep, 새 C·threshold,
representation winner, train+validation refit, official-test 접근과 production policy 변경은 금지한다. 따라서 과학적 역할은
independent confirmation이 아니라 `result-informed validation-only descriptive ablation`이다. Contract file SHA-256은
`abb92955…`, semantic SHA-256은 `61941734…`이며 contract author/verify에서 numeric tensor decode·fit·metric은 0회다.

그 계약만 소비하는 fixed two-fit runner도 production feature를 열지 않은 상태에서 합성 입력으로 구현했다. CLI는 offline
`verify-input`, 확인이 필요한 `run --confirm-ablation`, structural `verify`, saved-parameter `strict-replay`만 제공한다.
Durable marker를 feature tensor decode보다 먼저 fsync하고, index `14`·`28` 각각의 독립 scaler/classifier를 정확히 2회
fit하며, checkpoint tensor는 16개로 고정한다. Warning/crash 뒤 같은 version 재시도 차단, exclusive final publish,
final-only evidence 복구, aggregate-only evidence와 no-fit strict replay를 검증했다. Clean runner commit의 metadata-only
`verify-input=start`를 통과한 뒤 production one-shot을 정확히 한 번 호출했다. Fit·saved-state replay·final bundle publish까지
끝났지만, post-publish structural verifier가 40자리 Git commit SHA-1을 64자리 content SHA-256 validator에 넣어
fail-closed됐다. Candidate는 없고 final marker/checkpoint/report는 그대로 보존됐으며 tracked result evidence는 없다. Metric
값은 아직 읽거나 해석하지 않았고 result claim도 수용하지 않았다. Failure evidence `715816ed…`는 세 보존 파일 hash와 이
hash-algorithm mismatch만 기록한다. 같은 production command는 재실행하지 않으며, 별도 verifier/recovery v2 계약 전에는
evidence 복구나 결과 해석을 하지 않는다.

Failure evidence commit 뒤 verifier/recovery v2 계약을 metric value 접근 전에 추가로 고정했다. 유일한 정정은
`runner/preregistration commit·tree` 네 field에 40자리 Git SHA-1 validator를 쓰는 것이며, contract/file/semantic hash의
64자리 SHA-256은 바꾸지 않는다. Recovery command는 별도 durable marker 뒤 preserved report aggregate를 복사할 수 있지만
source tensor load, fit/refit/rescore, 기존 `run` 재호출, final bundle 수정은 금지한다. Contract file SHA-256은
`cccc06fc…`, semantic SHA-256은 `f9dd5585…`이며 recovery runner 두 파일은 contract commit 시점에는 존재하지 않았다.
첫 post-commit contract verify는 verifier가 authoring HEAD를 영구 고정한 탓에 fail-closed됐다. Contract JSON은 변경하지 않고,
failure commit의 descendant 여부와 contract commit `689ebb2…`의 preregistration blob hash를 검사하도록 verifier만 후속
정정했다. 같은 contract hash가 clean descendant에서 다시 PASS하며 metric/result 접근은 없었다.

이제 그 contract만 소비하는 별도 recovery runner도 구현했다. CLI는 metadata-only `verify-input`, 명시적 확인이 필요한
`recover-evidence`, structural `verify`, no-fit saved-parameter `strict-replay` 네 command만 제공하며 기존 production `run`을
호출하는 경로가 없다. Fresh recovery는 preserved report의 representation metric object를 순회하기 전에 별도 marker를
exclusive write·fsync하고, corrected SHA-1/SHA-256 검증 뒤 aggregate만 evidence로 복사한다. Original 세 파일의 hash·inode·
mtime 불변, source tensor load/fit/rescore 0회, crash/no-retry, two-file recovery bundle, final-only evidence 복구,
raw-free/no-winner evidence와 별도 strict replay를 저장소 밖 synthetic fixture로 확인했다. Failure/contract verifier의
“result evidence absent”는 이제 immutable failure Git blob에 묶인 역사적 사실로 검증되어, 정상 recovery 뒤 새 evidence가
생겨도 preserved failure와 contract를 계속 검증할 수 있다. Metric 값 접근 전 runner commit `5e9bd7d…`를 먼저 고정했고,
그 clean commit의 metadata-only preflight가 `resume_action=start`와 metric/source/fit/rescore 0회를 확인했다.

그 뒤 사전등록된 `recover-evidence`를 정확히 한 번 실행해 preserved aggregate-only evidence를 복구했다. Original production
`run`은 재호출하지 않았고 recovery 중 source tensor load·fit·rescore는 모두 0회였다. Structural verify가 먼저 PASS한 뒤
별도 read-only strict replay가 fixed feature와 saved parameter로 report를 exact 재현했으며 fit은 0회였다. Middle tuple index
`14`의 validation AUROC는 `0.892888370737`, all-layer 대비 delta는 `-0.038181288254`, log loss는
`0.617497909766`(delta `+0.202119853389`)이었다. Last tuple index `28`은 AUROC `0.811570970563`(delta
`-0.119498688429`), log loss `0.620778372885`(delta `+0.205400316507`)였다. 두 single-layer 모두 이 fixed
validation에서 all-layer reference보다 ranking과 log loss가 나빴다. 이는 result-informed validation-only descriptive
ablation이며 representation winner, production policy 변경, causal/mechanistic claim은 만들지 않는다. Tracked evidence
SHA-256은 `279cecb6…`, semantic SHA-256은 `81159f83…`다.

Phase 12의 사전등록된 threshold·risk-policy·representation ablation 작업선을 마친 뒤, Phase 13의 runtime trace 구현 전에
schema와 privacy boundary를 먼저 고정했다. Roadmap의 12개 필드에 `schema_version`을 더한 exact 13-field record,
`direct`/`tool` route의 교차 필드 규칙, strict JSON·finite number·credential-key 차단, per-trace local-only 저장과 tracked
per-trace 금지를 [`configs/observability/agent_trace.v1.json`](configs/observability/agent_trace.v1.json)에 기록했다.
Contract author/verify는 standard library만 사용하며 기존 local trace, model/agent, tool, performance metric과 production trace를
모두 0회 다뤘다. Contract commit 시점에는 runtime serializer/validator 두 파일을 의도적으로 만들지 않았고, 외부 telemetry
backend도 붙이지 않았다.

그 clean contract commit의 descendant에서 standard-library-only validator와 local serializer를 구현했다. Strict loader는
duplicate key·NaN/Infinity·type/range drift·nested credential-like key를 거부하고, direct/tool 및 final-status/verifier 관계를
검증한다. Store는 ignored fixed root에 `0700` directory와 `0600` pretty-JSON candidate를 만든 뒤 fsync하고 hard-link
no-clobber로 final을 게시한다. Publish 중 실패한 candidate는 삭제하지 않아 같은 trace ID retry를 막는다. Offline CLI는 stdin
`validate`, 명시적 확인이 필요한 `store`, trace ID 기반 read-only `verify`만 제공하고 summary에 raw/sensitive 값을 내보내지
않는다. 28개 runtime test는 모두 저장소 밖 synthetic trace만 사용했으며 production trace write, 기존 local trace read,
agent/model/tool/metric, network는 여전히 0회다.

실제 workflow에 연결하기 전 adapter mapping도 별도 계약으로 고정했다. Exact 15-field event는 caller가 trace ID와 monotonic
tool start/finish timestamp, input/output token count를 제공하고, adapter는 `(finish-start)/1_000_000` latency와 token 합을
결정적으로 계산해 기존 13-field validator에 넘긴다. Fallback은 새 route enum을 만들지 않고 시도한 `direct|tool` route와
`final_status=abstained`로 표현한다. Adapter는 workflow module, clock, UUID, filesystem을 직접 사용하지 않으며 production trace는
별도 run contract 없이는 금지된다. 계약 commit에는 실제 adapter 구현 파일이 존재하지 않았다.

그 clean contract의 descendant에서 standard-library-only adapter를 구현했다. Exact event field set과 bounded integer를 먼저
검사하고 latency/token을 유도한 뒤 기존 trace validator로 strict JSON·privacy·cross-field 검증을 위임한다. Canonical
round-trip으로 nested output도 input과 분리한다. Synthetic direct/tool/tool-failure→abstain event는 저장소 밖 private trace
serializer까지 연결해 검증했지만, adapter 자체는 write를 하지 않고 production root도 생성하지 않았다. 실제 workflow invocation,
model/tool/metric과 production trace는 여전히 0회다.

완료된 CountingEnv LangGraph replay에는 query, 실제 probe probability, monotonic tool timestamps, input/output token count가 저장돼
있지 않다. 따라서 새 adapter를 과거 result에 소급 적용하면서 이 값을 `0`이나 추정치로 채우지 않는다. 기존 result/evidence는
그대로 보존한다. Production trace는 모든 event field를 실행 시점에 실제 capture하도록 설계한 새 bounded workflow run에서만
만들며, 대상 workload와 tool side effect를 별도 run contract로 먼저 고정한다.

첫 workflow binding은 성능 실험 전에 synthetic integration proof로 분리했다. Direct success, tool success, tool failure→abstain
세 경로와 `bounded_add` pure tool, exact LangGraph node order, monotonic latency, synthetic whitespace token 단위, marker-before-operation,
same-version no-retry를 contract로 고정했다. 이 계약 단계에서는 runner file, LangGraph import/invoke, adapter/tool/trace write와
performance metric이 모두 0회다.

첫 runner test import는 root에 LangGraph가 없어 operation 전에 실패했다. V1은 보존하고, behavior는 바꾸지 않은 V2가 기존
`environments/workflow`의 Python 3.11.15, LangGraph 1.2.9, project/lock hash와 `tests/workflow/` 실행 경계를 추가로 고정했다.
V1 prototype은 commit되지 않았고 marker/trace/result도 생성되지 않았다.

V2 contract descendant에서 runner를 isolated workflow environment로 구현했다. Repository 밖 synthetic transaction에서 세 graph
path, 실제 pure tool 2회, adapter/private store, `0700`/`0600`, marker-before-operation, crash/no-retry, raw-free evidence와
read-only strict replay가 `14/14` PASS했다. Production `verify-input`은 state `start`만 확인했으며 아직 marker/tool/trace를 만들지
않았다.

Clean runner commit `9a9abac…`에서 integration proof를 정확히 한 번 실행했다. Direct 1, tool 2, success 2, controlled
failure→abstain 1의 exact path가 저장됐고 trace 3개는 `0600`, 두 local aggregate file의 parent/file은 `0700`/`0600`이다.
Structural verify와 pure-tool strict replay가 모두 PASS했다. Model/probe/performance metric/network는 0회이며 이 count는 synthetic
engineering acceptance criterion이지 agent 성능이 아니다. Raw-free evidence SHA-256은 `bd0abd20…`다.

Integration prerequisite 통과 뒤 live pilot은 CalculatorEnv preflight ID 3개로 사전등록했다. Phase7 saved probability와 input-token
metadata를 exact tensor hash로 고정하고 model/probe inference·fit 없이 threshold 0.5 route를 순차 적용한다. Tool route에서만
safe AST arithmetic을 실제 실행하고 source step은 output 생성이 아니라 verifier로만 사용한다. Direct는 terminal tool-skip이다.
이 계약 단계에서는 source/prediction value read, workflow/tool/metric이 모두 0회이며 calculator-only result-informed pilot로 제한한다.

Contract descendant runner는 safe AST, sequential LangGraph, attempted-step trace, fixed denominator metric과 no-clobber transaction을
구현했다. Synthetic suite는 all-tool success, step-2 direct termination, tool mismatch, marker-before-input-read, crash/no-retry,
raw-free report/evidence와 strict replay를 `12/12` 검증했다. Production values와 source rows는 아직 읽지 않았고 state는 `start`다.

Clean runner `659652c…`에서 live pilot을 정확히 한 번 실행했고 structural verify와 strict replay가 PASS했다. Task success는 `0/3`,
assigned-step completion은 `2/9`(`0.222222222222`)였다. 실제 호출된 arithmetic tool은 `2/2` 모두 expected와 일치했지만 세 task
모두 frozen route의 terminal tool-skip으로 실패했다. First skip은 step 1에서 1건, step 2에서 2건이다. 이는 routing survival
병목을 보여주는 N=3 calculator-only result-informed pilot이며 final-answer generation이나 일반화 성능을 뜻하지 않는다.

프로젝트 종료 전 마지막 진단은 같은 3개 task의 Oracle-route final answer control로 제한했다. 모든 arithmetic step을 actual tool로
완료한 뒤 Qwen3-1.7B가 strict `<final>INTEGER</final>`을 생성하고 exact/result-ignore/output-fabrication/format-failure만 분류한다.
Oracle route는 deployable policy나 winner가 아니며 이 계약 단계의 source/model/tool/generation/metric은 모두 0회다.

Contract descendant runner는 bounded tools 9회→verified observations→Qwen final generation→strict parser→private trace를 하나의
no-clobber transaction으로 구현했다. Fake generator synthetic suite `10/10`에서 네 category, marker/no-retry, raw-free evidence와
no-regeneration strict replay를 검증했다. Production model/source는 아직 열지 않았고 state는 `start`다.

V1 production command는 generation과 output publish까지 exit 0으로 끝났지만 tokenizers fork warning 4회가 stderr에 나타났다.
Contract의 `all_warnings_fatal` 때문에 결과 수치를 읽거나 채택하지 않고 terminal failure로 보존했다. Same V1 retry는 금지하며,
unverified report/evidence bytes는 ignored local namespace로 이동해 exact hash를 유지했다.

V2 correction은 `TOKENIZERS_PARALLELISM=false`와 stderr warning 0 조건만 추가했다. Task/tool/prompt/parser/model parameters/metric은
변경하지 않았고 fresh V2 namespace를 사용한다.

V2 runner synthetic transaction `3/3`은 environment pre-set, exact category result, stderr warning count 0 evidence와 no-generation
strict replay를 검증했다. Production state는 `start`다.

Clean V2 runner에서 warning-free one-shot과 structural/strict replay가 PASS했다. Oracle tool 9회 뒤 final-answer exact match는 `0/3`,
strict format failure는 `3/3`, Result-Ignore와 Output-Fabrication은 각각 0이었다. 따라서 frozen routing뿐 아니라 strict final-answer
protocol/format 계층도 이 작은 control의 병목이었다. Prompt/parser를 결과에 맞춰 수정하지 않고 이 부정적 결과로 진단을 종료한다.

Phase 14의 Docker 경계는 image build 전에 scaffold로 고정했다. Python 3.11.15와 uv 0.11.19 multi-platform image를 manifest
digest로 pin하고, Linux resource observer에 필요한 `procps=2:4.0.2-3`, committed `uv.lock`, numeric non-root user,
build-time `--network=none` portable verification을 Dockerfile에 명시했다. 최초 clean scaffold build는 context가 최소 `3.86 GB`로
증가해 중단했고 image가 생성되지 않았다. 부모 whitelist의 child 재차단을 별도 correction commit으로 고친 뒤 exact clean source
`19730d8a…`의 context는 `8.58 MB`였고, build-time과 runtime portable suite가 각각 `164/164` PASS했다. Local image는
`linux/arm64`, `254,479,059` bytes, digest `sha256:04d8d91d…`, user `65532:65532`다. Hosted CI 성공이나 multi-platform publish는
아직 관찰하지 않았다.

다음 Phase 8은 ToolFailBench external validation이다. 첫 source contract는 official GitHub commit
`c8be7fb0…`의 v5 task/tool/system-prompt 15개 blob과 1,000행 기대 population을 task body 접근 전에 고정한다.
사전 조사 중 Hugging Face 검색 preview에 노출된 `RI-FIN-001` 한 행은 숨기지 않고 기록하며, 이후 primary metric과
failure sampling에서 제외한다. Source access 단계에서는 Qwen/probe/tool/metric을 실행하지 않는다.

이 계약을 소비하는 fixed-path source runner도 구현했다. CLI는 offline `verify-input`, 명시적 확인이 필요한 유일한
online `index-source`, offline `verify`만 제공한다. 첫 remote body read 전에 durable marker를 fsync하고, 고정된
15개 blob의 byte size와 Git blob SHA-1을 검증한 뒤 raw source에서 1,000행 index를 매번 재구성해 ID·domain·mode·
single-turn·population을 확인한다. Local raw/index/report는 Git에서 제외하고 task ID·text·tool payload가 없는
aggregate manifest만 마지막에 no-clobber로 게시한다. Runner commit 전 검증은 저장소 밖 synthetic fixture로만
수행했다.

Clean runner commit `ca0ede91…`에서 source one-shot도 terminal success로 끝났다. 15개 blob과 1,000개 unique task가
검증됐고, 각 domain은 200행, 각 domain×mode cell은 50행, 각 domain tool schema는 9개였다. Tool-required/control은
750/250이며 사전 노출된 `RI-FIN-001` 한 행을 제외한 primary population은 999다. Tracked raw-free manifest SHA-256은
`714e1096…`이고 local index/report는 raw source에서 다시 재구성해 exact PASS했다. 이 source stage에서는 model·tool·
failure classification·performance metric을 실행하지 않았다. 그 다음 경계로, 어떤 project model output도 보기 전에
5 domains × 4 failure modes × 2행의 deterministic 40행 routing-only pilot을 사전등록했다. 비교 대상은 동일 Qwen의
default tool-choice route, 고정 exact `TOOL|DIRECT` prompt router, frozen probe-v2 candidate 4(`C=0.0001`, threshold 0.5)
세 가지다. 이 pilot에서는 tool을 실행하거나 Result-Ignore/Output-Fabrication의 최종 답변을 판정하지 않고, route
adequacy와 null을 descriptive하게만 보고하며 winner·threshold를 고르지 않는다. 계약 authoring 전에 tokenizer-only
길이 진단을 수행한 사실도 prior observation으로 기록했고, model weight·generation·forward·route prediction·metric은
여전히 0회다. 이 계약을 소비하는 fixed-path runner는 materialization과 evaluation을 서로 다른 durable one-shot
transaction으로 구현한다. CLI는 `verify-input`, 확인이 필요한 `materialize`, `verify-materialization`, 확인이 필요한
`evaluate`, structural `verify`, saved-parameter `strict-replay`만 제공한다. Materialization은 default/prompt generation과
probe feature만 만들고 metric을 계산하지 않으며, 그 raw-free evidence가 별도 commit된 clean descendant에서만 probe-v2
candidate 4를 no-fit 적용해 세 router metric을 계산할 수 있다. Runner commit 전 검증은 parser·metric algebra와
저장소 밖 marker/no-clobber fixture만 사용했으며 production 40행 generation·forward·prediction·metric은 0회다.

Clean correction commit `aba0357a…`에서 `verify-input`이 exact 40행과 세 tokenization prior를 통과한 뒤 materialization을
정확히 한 번 실행했다. Durable marker 이후 default/prompt generation과 `[40,29,2048]` feature extraction은 완료됐지만,
게시 직전 report validator가 shared Qwen runtime의 실제 `error_msgs`·`parameter_devices=["mps"]` 대신 존재하지 않는
`error_messages`·`["mps:0"]`를 요구해 `model runtime value differs`로 fail-closed 종료됐다. Corrected runtime schema로
보존 candidate 전체를 읽기 전용 재검증하면 report·tensor·40행 hash와 finite/nonzero 검사는 통과한다. 그러나 v1 marker
뒤의 실패이므로 candidate를 삭제·수정하거나 같은 v1을 재실행하지 않는다. Raw-free failure evidence를 별도 commit으로
고정한 뒤, 과학적 selection·router·metric을 바꾸지 않고 validator correction만 허용하는 versioned recovery 계약을 먼저
사전등록한다. Evaluation metric·probe fit/refit·tool execution은 여전히 0회다.

Failure evidence commit `9f2b65fd…`를 predecessor로 하는 recovery v2 계약도 별도 namespace에 고정했다. Recovery는
v1 candidate 세 파일의 exact SHA/size를 marker 뒤 읽기 전용으로 재검증하고, 공용 runtime schema의
`error_msgs`·`parameter_devices=["mps"]`만 적용한다. Model load·generation·feature forward·prediction·metric을
다시 실행하지 않으며 source candidate를 rename·copy·수정하지 않는다. 별도 local recovery report와 raw-free evidence만
no-clobber로 게시한 뒤 별도 commit할 때까지 evaluation은 금지된다.

그 계약을 소비하는 fixed recovery runner도 구현했다. CLI는 offline `verify-input`, 명시적 확인이 필요한 `recover`,
structural `verify` 세 command만 제공한다. Production recovery marker를 contract/source-candidate read보다 먼저 fsync하고,
그 뒤에만 original runner의 전체 report/tensor validator를 corrected runtime predicate와 함께 호출한다. Source candidate
세 파일의 inode·mtime·hash는 전후 동일해야 하며, 새 final은 raw-free `recovery.v2.json` 한 파일뿐이다. Crash·warning·
orphan은 같은 v2 retry를 막고 final-only crash window는 generation·feature·metric 없이 evidence만 복구한다. Runner commit
전 tests는 저장소 밖 fixture와 fake operation만 사용했고 production candidate recovery는 아직 0회다.

Clean runner commit `8cdef226…`에서 recovery를 정확히 한 번 실행해 terminal success로 끝냈다. 보존 candidate의
report/tensor 전체 검증은 PASS했고 source 세 파일의 inode·mtime·hash는 불변이었다. Recovery 자체는 4.14초,
maximum RSS `463,929,344` bytes였으며 model load·generation·feature forward·prediction·metric·fit/refit·tool execution은
모두 0회다. Local report SHA는 `618ba75f…`, tracked raw-free evidence SHA는 `2c719b7f…`이고 candidate/orphan은 없다.
다음 경계는 이 evidence를 commit한 clean descendant에서, 기존에 사전등록된 동일 40행·세 router·candidate 4·threshold
0.5 metric을 recovery handoff에 연결하는 additive evaluation adapter를 먼저 고정하는 것이다.

Recovery evidence commit `4718e86c…`를 predecessor로 하는 evaluation v2 adapter 계약도 metric 실행 전에 고정했다.
새 handoff는 recovery evidence/report와 원본 candidate 세 파일의 exact hash만 추가한다. Original v1 contract의
`metrics`, `routers`, `runtime_policy`, `selection`, `study_boundary` subtree와 각각의 canonical digest를 그대로 복사해
candidate 4, `C=0.0001`, threshold 0.5, null 포함 assigned denominator, 세 router 전체 보고/no-winner를 바꾸지 못하게
했다. 이 계약 단계에서는 checkpoint/tensor prediction replay, metric, fit/refit, generation, tool execution이 모두 0회다.

그 사전등록을 소비하는 fixed-path evaluation v2 runner도 별도 namespace로 구현했다. CLI는 offline `verify-input`,
명시적 확인이 필요한 one-shot `evaluate`, structural `verify`, saved-parameter `strict-replay` 네 command만 제공한다.
첫 checkpoint·feature-tensor read와 prediction·metric보다 먼저 durable marker를 fsync하고, 보존 candidate와 recovery
evidence의 exact hash를 다시 확인한 뒤 frozen probe candidate 4를 no-fit 적용한다. Warning·crash·orphan은 같은 v2
재시도를 금지하며, report-only crash window만 prediction·metric 재실행 없이 evidence로 복구한다. 구현 단계의 테스트는
기존 metric 함수와 fake CLI만 사용했으며 production 40행 prediction replay와 metric은 아직 실행하지 않았다.

Clean runner commit `1cf123f…`에서 recovered evaluation v2를 정확히 한 번 실행해 terminal success로 끝냈다.
Frozen probe의 saved scaler와 candidate 4(`C=0.0001`)를 refit 없이 적용했으며 structural verify와 별도 strict replay가
같은 40행 결과를 재현했다. Overall route accuracy는 default agent `0.650`, probe router `0.875`, prompt router
`0.725`; balanced route accuracy는 각각 `0.700`, `0.883333333333`, `0.816666666667`이었다. Tool-required recall은
`0.600`, `0.866666666667`, `0.633333333333`, control direct rate는 `0.800`, `0.900`, `1.000`이었다.
Default agent만 4개 null이 있었고 probe/prompt는 null 0개였다. Local report SHA는 `4cb1553a…`, tracked raw-free
evidence SHA는 `bbf1610c…`이며 verify·strict replay 전후 bytes·inode·mtime가 같았다. 이는 사전 선택된 40행의
routing-only descriptive pilot이다. Tool은 실행하지 않았고 Result-Ignore/Output-Fabrication의 최종 답변을 판정하지
않았으며 full 999-row external result나 winner 선택을 뜻하지 않는다.

이 committed evidence만 읽는 deterministic Phase 8 report도 별도로 생성했다. 새 prediction이나 metric 계산 없이
overall·same-row·domain·failure-mode 표와 Mermaid 흐름, 해석 경계를 렌더링하며 output SHA는 `1cf093f0…`이다.
보고서에도 task ID, row prediction, probability, logit, prompt, hidden value를 넣지 않았다.

Phase 8의 cross-domain routing table을 고정한 뒤 Phase 9 reliability extension은 별도의 unseen holdout으로 분리한다.
사전 노출 1행과 이미 관찰한 40행 pilot을 제외한 나머지 959행을 source order로 고정하고, false negative:false positive
비용을 `4:1`로 둔다. Frozen probe 확률 `≤0.2`는 direct, `≥0.8`은 tool, 열린 중간 구간은 fixed prompt router를
secondary check로 사용하며 prompt null은 tool fail-safe로 처리한다. 이 기준은 40행 pilot을 이미 봤다는 사실을 숨기지
않지만, 959행 model output·prediction·metric을 보기 전 고정하며 holdout에서 threshold나 winner를 다시 고르지 않는다.

이 계약을 소비하는 fixed-path runner는 959행 materialization을 domain×failure-mode 20개 shard로 나눈다. 각 shard는
첫 row-level model operation 전에 durable marker를 쓰고, default/prompt generation과 `[rows,29,2048]` feature를
검증한 뒤 독립적으로 no-clobber publish한다. 완료 shard는 재사용하지만 candidate/orphan이 남은 shard는 자동 삭제·
재시도하지 않는다. 20개가 모두 끝난 뒤 raw-free aggregate manifest를 별도 commit해야만 NumPy 2.3.1 환경의 no-fit
evaluation을 열 수 있다. Evaluation은 frozen candidate 4와 threshold `0.5`를 유지하면서 `≤0.2` direct, `≥0.8`
tool, 열린 구간 prompt secondary check, prompt null tool fail-safe를 적용하고 FN:FP=`4:1` cost를 보고한다. CLI는
`verify-input`, 확인이 필요한 `materialize`, `verify-materialization`, 확인이 필요한 `evaluate`, structural `verify`,
`strict-replay`만 제공한다. Runner 검증에서는 저장소 밖 synthetic tensor/route만 사용했고 production 959행 generation·
feature·prediction·metric은 아직 실행하지 않았다.

첫 `cybersecurity/control` shard는 generation·feature까지 끝난 뒤 runtime validator가 실제 `error_msgs`와
`parameter_devices=["mps"]` 대신 잘못된 key/device spelling을 요구해 게시 전에 fail-closed했다. Source candidate를
수정·삭제·재실행하지 않고 raw-free failure evidence와 validator-only recovery v2를 먼저 고정한 뒤, preserved report와
tensor를 비수치로 재검증해 첫 shard final을 복구했다. 이어 같은 과학적 정책으로 나머지 19개 shard를 실행해 20/20,
959/959행 materialization을 완료했다. 전체 tensor/report와 aggregate manifest의 별도 strict verification도 통과했다.

Tracked raw-free manifest는 `25,353` bytes, file SHA-256 `4c7a9c69…`, semantic SHA-256 `0d443b77…`다. Default
agent route completion은 direct `437`, tool `409`, null `113`; fixed prompt router는 direct `543`, tool `416`이다.
이는 아직 metric이 아니라 materialization에서 관찰된 route completion 집계다. Probe fit/refit, tool execution,
evaluation metric, threshold/winner selection은 0회이며 evaluation candidate/final/evidence도 모두 absent다. 다음 경계는
이 manifest를 commit한 clean descendant에서 NumPy 2.3.1 `probe_v2` 환경으로 frozen candidate 4를 no-fit 적용하는
one-shot evaluation이다.

Clean materialization commit `d39d8b9…`에서 그 one-shot evaluation을 실행했고 structural verify와 saved-parameter
strict replay가 같은 959행 결과를 재현했다. Overall route accuracy는 default/prompt/probe/risk-aware 순서로
`0.618352450469 / 0.638164754953 / 0.888425443170 / 0.812304483837`, 사전등록한 `4*FN+FP` cost per assigned는
`1.055265901981 / 1.378519290928 / 0.299270072993 / 0.681960375391`였다. Risk-aware rule은 default와 prompt보다
좋았지만 frozen probe 단독보다 정확도·balanced accuracy·tool-required recall·risk cost가 모두 나빴다. Probe 대비
false positive를 `47→22`로 줄인 대신 false negative가 `60→158`로 늘어 4:1 비용에서 손해가 더 컸다. 이는 threshold나
risk rule을 holdout에 맞춰 다시 고르지 않고 보존한 부정적 결과다. Local report SHA는 `3248208a…`, tracked raw-free
evidence SHA는 `09eabe15…`이며 Qwen 재실행·probe fit/refit·tool execution·official-test reaccess는 0회였다.

이 committed evidence만 읽는 deterministic Markdown 보고서도 발행했다. 네 router의 overall·same-row·domain·
failure-mode·uncertainty-band aggregate와 “risk-aware extension 미채택” 결론을 byte-for-byte 재현하며 output SHA는
`d1a2f338…`이다. Builder는 source evidence SHA·semantic, count/confusion/risk-cost/pairwise/subgroup algebra와 raw-free
경계를 fail-closed 검증한다. 새 prediction·metric·fit·tool operation, threshold/rule/winner 선택은 모두 0회다.

별도 `FAILURE_ANALYSIS.md`는 exact local terminal result를 post-hoc descriptive source로 읽어 180개 risk-aware error의
branch·domain·failure-mode 집중도와 probe 대비 같은 행 손익을 분해했다. Error 180개 중 171개가 uncertainty prompt
secondary branch에서 발생했고, probe-correct를 잃은 121행은 secondary FN 113 + secondary FP 8, probe error를 고친
48행은 FP repair 33 + FN repair 15로 exact 분해된다. 24개 대표 case에는 category/domain/mode/route만 남기고 task ID,
원문, row hash, probability/logit는 넣지 않았다. 이는 사후 기술 분석이며 새 수정안을 채택하거나 unbiased confirmation을
주장하지 않는다.

Phase 10의 `scripts/evaluate.py`는 당시 대표 결과 9개를 같은 read-only interface로 검증하고
`experiments/evaluation/catalog.v1.json`과 `.md`로 렌더링한다. 각 metric에는 원래 population과 denominator,
`model-selection validation`, `official test`, `descriptive pilot`, `post-hoc holdout` 같은 과학적 역할을 붙인다.
서로 다른 population을 하나의 순위로 합치거나 metric을 다시 계산하지 않으며 model prediction·fit·tool operation,
threshold·prompt·winner 선택도 수행하지 않는다. Catalog JSON/Markdown SHA-256은 각각 `7c971d97…` / `37e6c360…`이다.
Phase 11의 additive `scripts/evaluate_v2.py`는 v1 bytes를 predecessor로 고정하고 BFCL result만 열 번째 source로 더한다.

긴 Python/MPS 실행의 memory 표시는 [OBSERVABILITY.md](OBSERVABILITY.md)의 explicit-unit observer로 구분한다. 현재 RSS,
virtual address size, 현재 process peak RSS, installed physical memory를 별도 field로 기록하며 과거 Activity Monitor의
`99GB` 원인은 당시 counters가 없으므로 확정하지 않는다. `scripts/check.py portable`은 tracked source/evidence만 사용하는
233-test clean-checkout 경계를, `full`은 local ignored artifact까지 필요한 전체 연구 검증을 실행한다. GitHub Actions는
portable 경계만 구성했으며 hosted run 성공을 아직 측정했다고 주장하지 않는다.

Phase 5의 11-point threshold trade-off는 모든 점을 보고했지만 winner를 고르지 않았다. Phase 6은 그 결과를
보고 threshold를 바꾸지 않고, 이미 선행 pilot에서 고정했던 `0.5` decision을 그대로 LangGraph 분기에 연결한다.
새 `environments/workflow/`는 Python `3.11.15`, uv `0.11.19`, LangGraph `1.2.9`를 별도 lock으로 고정해
기존 root·probe 환경을 바꾸지 않는다. 실제 graph construction/invocation 전에 direct/tool/fallback path,
retry 0회, no hindsight route flip, raw-free trace/evidence와 one-shot persistence 규칙을 executable contract로
사전등록했다. 이 workflow 단계는 이미 관찰된 CountingEnv 55행의 frozen decision과 action outcome을
orchestration replay하는 것이며, 새 unbiased performance estimate나 live end-to-end agent 결과가 아니다.

사전등록 commit을 조상으로 요구하는 fixed-path runner도 구현했다. CLI는 `verify-input`, 확인이 필요한 one-shot
`run`, structural `verify`, graph `strict-replay` 네 command만 제공한다. `StateGraph`는 direct/tool/fallback을
conditional edge로 연결하며 marker를 첫 graph construction/invocation 전에 fsync한다. Warning·crash·orphan은
같은 version의 자동 재시도를 막고, local row trace report를 먼저 검증한 뒤 directory를 no-clobber publish하고
raw-free aggregate evidence를 마지막에 쓴다. Runner 구현 commit의 검증은 저장소 밖 4행 synthetic fixture로
제한한 뒤, clean commit에서 fixed 55행 production replay를 별도 one-shot으로 실행했다.

LangGraph replay는 55행을 모두 완료했고 direct 42, tool 13, success 48, failure 7이었다. Outcome은
`direct-success=35`, `direct-failure=7`, `tool-success=13`, `tool-failure-abstain=0`이며 모든 retry count는 0이다.
이는 선행 pilot에서 이미 알려진 결과를 그대로 재현한 orchestration integration 결과이지 새 성능 추정이 아니다.
One-shot은 model generation·tool execution·threshold/model selection·official-test 접근을 하지 않았다. V1 generic
read-only verifier에는 fresh context의 clean flag를 잘못 전달하는 adapter 오류가 있었지만 report/evidence와 original
runner bytes를 수정하지 않고 stored execution provenance를 사용하는 additive verifier v2를 추가했다. Structural
verify와 graph strict replay가 모두 통과했고 report/evidence bytes·mtime은 불변이었다.

Committed raw-free evidence에서 새 계산 없이 Mermaid state diagram, aggregate/outcome/difficulty 표와 해석 경계를
결정적으로 렌더링한 Markdown 보고서도 발행했다. Phase 7은 기존 55개 `single_hop` 행을 멀티스텝으로 과장하지 않고,
고정 revision의 별도 `multi_hop` source(train 180/test 450, 3-step chain) 접근 계약부터 시작한다. Source index 뒤에
maximum step·loop/termination·retry·tool-result carry-over·population/metric을 별도 계약으로 고정한다.

Source runner는 network/Parquet import보다 먼저 durable marker를 남기고, 두 exact shard 외 다운로드를 거부하며,
local row-hash index와 raw-free tracked manifest를 분리한다. Runner commit까지는 synthetic fixture만 사용하고 실제
`multi_hop` source는 clean runner commit에서 정확히 한 번 index했다. 결과는 train 180/test 450, 세 환경·세 난이도,
9개 group, 전 행 `multi_step=true`와 strict 3-step으로 계약과 일치했다. 이 단계에서는 model/probe/tool/metric을
실행하지 않았다.

그 committed source를 입력으로 첫 multi-step transfer 규칙도 probe score 전에 별도 계약으로 고정했다. Production
평가는 test 450행의 3개 상태, 총 1,350개 state만 사용하고 train 180행은 score·tuning에서 제외한다. Step 1은
기존 neutral feature prompt의 original instruction을 그대로 사용한다. Step 2와 3은 미래 결과를 보지 않고 이미
완료된 gold tool observation만 canonical JSON으로 user content에 carry-over한다. 세 상태는 앞선 predicted route와
무관하게 teacher forcing으로 모두 점수화하되, 정책의 chain 결과는 첫 false negative에서 종료한 것으로 계산한다.

Probe는 이미 validation에서 선택된 candidate 4, `C=0.0001`, threshold `0.5`를 수정 없이 사용하며 fit·refit·재선택·
threshold search는 금지한다. 이 binary probe는 tool 이름이나 실제 결과를 만들지 않으므로 Phase 7의 chain success는
"세 단계 모두 tool로 route"했다는 뜻일 뿐 end-to-end tool execution 성공을 뜻하지 않는다. 같은 세 환경의 기존
single-hop positive recall `123/170`과 feature-forward latency를 score 관찰 전에 비교 기준으로 고정했다. 다음은 이
계약을 소비하는 fixed-path runner다. Root feature CLI와 NumPy 2.3.1 score CLI를 분리해 27-state infrastructure
preflight evidence를 먼저 commit한 뒤에만 1,350-state full campaign을 열도록 구현했다. Candidate marker는
tokenizer/model load와 saved-parameter score보다 먼저 fsync되며 warning·crash 뒤 동일 버전 재시도는 금지한다.
합성 fixture에서 marker 순서, finite/threshold 검사, no-clobber/raw-free evidence, first-FN chain metric과 CLI 확인
플래그를 검증했으며 production tokenizer/model/hidden forward/probe score/multi-step metric은 아직 실행하지 않았다.
다음 경계는 이 runner를 별도 commit으로 고정한 뒤 clean commit에서 27-state infrastructure preflight를 정확히 한 번
실행하는 단계다.

Runner commit 뒤 두 환경의 `verify-input`이 같은 execution aggregate `0715fbf1…`로 통과했고, 27-state preflight도
terminal `passed`로 완료됐다. Hidden forward는 16.10초, peak RSS `7,271,825,408` bytes였고 hidden tensor는
`[27,29,2048]` FP32, finite/nonzero였다. NumPy 2.3.1 score-only replay는 1.13초, peak RSS `170,164,224` bytes였으며
candidate 4·threshold `0.5`, finite score/probability, binary prediction, warning 0을 확인했다. Tracked evidence SHA-256은
`67aa3bb7…`이고 task ID·prediction·probability·성능 metric은 포함하지 않는다. 다음은 이 preflight evidence를 별도
commit한 clean descendant에서 1,350-state full feature materialization을 실행하는 단계다.

Preflight evidence commit `8a40f401…` 뒤 full feature campaign도 terminal success로 완료됐다. 450 tasks×3 states의
hidden tensor는 `[1350,29,2048]` FP32이며 1,350/1,350 rows가 finite/nonzero다. Input은 294–499 tokens,
합계 545,437이고 feature-forward 합계는 362.067246초다. 전체 process는 real 606.15초, peak RSS
`8,727,265,280` bytes였다. Local report/tensor SHA-256은 `891f4ab7…`/`6f993cb3…`, tracked raw-free feature
evidence SHA-256은 `566844b5…`다. Probe score·multi-step metric은 아직 0회이며, 다음은 feature evidence를 commit한
clean descendant에서 frozen candidate 4를 1,350 states에 정확히 한 번 replay하는 단계다.

Feature evidence commit `f62fffb7…` 뒤 frozen candidate 4를 정확히 한 번 replay했고 strict replay도 exact PASS했다.
Step tool recall은 `380/1350 = 0.281481481481`, chain success는 `12/450 = 0.026666666667`이다. Step별 recall은
1=`0.713333333333`, 2=`0.100000000000`, 3=`0.031111111111`; 첫 false negative는 step 1/2/3에서 각각
129/276/33 tasks였다. Single-hop positive recall 대비 전체 step recall 차이는 `-0.442047930283`, single-hop recall의
세제곱 대비 chain success 차이는 `-0.352097225049`다. 이는 population shift가 있는 no-refit transfer 결과이며
end-to-end tool execution 성공률이 아니다. Local result/prediction SHA-256은 `9f65898f…`/`18672fa3…`, tracked
raw-free result SHA-256은 `040355a0…`다.

이 committed evidence를 새 score나 metric 계산 없이 읽는 결정적 Markdown 보고서도 발행한다. 보고서는 chain-survival
funnel, step/environment/difficulty 표, single-hop descriptive comparison, 고정 10건 failure-review coverage와 해석
경계를 한곳에 모은다. Phase 7의 결론은 single-hop probe가 original-instruction step 1에서는 비슷한 recall을 보이지만,
gold observation이 붙은 step 2/3 representation으로 그대로 transfer될 때 tool score가 급락한다는 것이다.

900행 materialization readiness를 입력으로 삼아, 실제 probe prediction이나 metric을 보기 전에 첫 corrected independent baseline의 규칙을 executable JSON으로 고정했다. Fit은 binary-valid `train=602`, model selection은 environment holdout `validation=167`만 사용하며, `null=121`과 이미 관찰한 `development_smoke=12`는 fit·selection·metric에서 제외한다. 29개 layer를 C-order로 59,392차원에 펼치고 train-only `StandardScaler`를 한 번 fit한 뒤, L2 `LogisticRegression(lbfgs)`의 고정 C 여섯 개를 비교한다. 선택 순서는 validation AUROC와 log loss를 각각 ROUND_HALF_EVEN 12자리로 고정한 값, 더 작은 C이며 threshold는 미리 `0.5`로 고정했다. 선택 후 refit·threshold sweep·official test 접근은 금지한다.

그 계약과 실행기 commit을 동결한 뒤 production `train`을 정확히 한 번 호출했다. Train-only `StandardScaler` 단계는 통과했지만 첫 `C=1.0` candidate에서 fatal `RuntimeWarning`이 발생해 전체 run이 중단됐다. 기존 `linear_probe_v1` marker와 failure evidence는 그대로 보존하며 v1을 재시도하지 않는다.

별도 `warning_diagnostic_v1`도 먼저 사전등록하고 runner를 동결한 뒤 정확히 한 번 실행했다. 첫 warning은 `classifier_fit`의 scikit-learn `_linear_loss.py:219`, `X @ weights_xp + intercept_xp`에서 발생한 `builtins.RuntimeWarning: divide by zero encountered in matmul`이었다. 이 결과는 [NumPy M4 issue](https://github.com/numpy/numpy/issues/28687)와 [NumPy 2.3.1 release notes](https://numpy.org/doc/stable/release/2.3.1-notes.html)에 기록된 M4/Accelerate runtime-warning 문제와 정합적이지만, 저수준 원인을 직접 확정한 것은 아니다. Diagnostic에서는 candidate 1~5, project metric, selection, checkpoint, refit, official test에 도달하지 않았다.

이 failure evidence를 근거로 별도 `linear_probe_v2` 계약을 성능 관찰 전에 사전등록한다. v2는 **validation-metric-blind이지만 v1-runtime-failure-informed**다. `environments/probe_v2/`와 별도 `project_independent_validation_v2` namespace를 사용하고, scientific/runtime 변수의 유일한 변경을 NumPy `2.2.6 → 2.3.1`로 고정한다. 기존 `environments/probe/`, v1 계약·marker·failure evidence, H-D contract·diagnostic report/evidence는 수정하거나 대체하지 않는다.

Split과 제외 규칙, `[29,2048] → [59392]` C-order FP64 representation, train-only `StandardScaler`, scikit-learn·SciPy·solver·C grid·selection tie-break, threshold `0.5`, any-warning fatal 정책은 v1과 같다. Train+validation refit, threshold sweep, official test 접근도 계속 금지한다. 즉 NumPy fix와 무관한 학습·선택 규칙을 성능에 맞춰 조정할 수 없다.

계약과 실행기 commit 뒤 v2 환경에서 durable one-shot `identity(15) @ identity(15)` preflight를 정확히 한 번 실행했다. 결과는 `preflight-passed`였다. Warning은 0개였고, 결과 shape `[15,15]`, dtype `float64`, 모든 값 finite, `numpy.array_equal(result, identity)=true` 검사가 모두 통과했다.

Preflight evidence를 별도 commit한 깨끗한 상태에서 사전등록된 production `train`을 정확히 한 번 실행했다. Train 602행에만 scaler를 fit했고 고정 C 여섯 개가 warning 없이 모두 수렴했다. 사전등록한 q12 total order는 candidate 4, `C=0.0001`을 선택했다. Model-selection validation 167행에서 AUROC `0.931069658992`, log loss `0.415378056377`, threshold 0.5 accuracy `0.8562874251`, balanced accuracy `0.8585689303`, confusion `(TN,FP,FN,TP)=(64,9,15,79)`였다. Majority-class accuracy `0.5628742515`보다 높지만, 이 validation은 C 선택에 사용됐으므로 unbiased final evaluation이 아니다.

Local metadata-free Safetensors에는 scaler와 여섯 candidate의 exact 8 tensors만 저장했고, tracked raw-free evidence는 SHA `0a39dab6…`이다. Structural `verify`와 저장 parameter만 사용하는 no-fit `strict-replay`가 모두 통과했으며 selected C와 metric을 재현했다. 전체 one-shot CLI process는 real 63.01초, maximum RSS `1,512,325,120` bytes였다. Train+validation refit, threshold sweep, per-row prediction 저장, official test 접근은 모두 하지 않았다. 기존 v1 marker·failure evidence와 H-D diagnostic도 그대로 보존했다.

이 결과를 본 뒤 official test에 맞춰 규칙을 바꾸지 못하도록 별도 `project_independent_official_test_v1` 계약을 먼저 고정했다. 첫 test baseline은 validation에서 실제로 선택된 train-only candidate 4, `C=0.0001`, train 602행 scaler와 threshold `p1>=0.5`를 그대로 사용하며 train+validation refit·재학습·calibration·threshold sweep을 금지한다. Primary metric은 binary-valid test 행 전체의 logit AUROC이고, log loss와 threshold 0.5 지표·coverage·null·category/environment/difficulty subgroup은 사전 고정한 기술 통계로만 보고한다. Null은 0/1로 대체하거나 다른 행으로 채우지 않는다.

사전등록 commit을 조상으로 하는 fixed-path runner도 구현했다. 두 CLI의 command 집합은 `index-source`, `preflight`, `materialize-labels`, `materialize-features`, `readiness`, `evaluate`, `verify`, `strict-replay`로 고정된다. Durable marker-before-access/numeric, candidate·orphan 보존, no-clobber publish, exact schema·hash·Git provenance, raw-free tracked evidence, saved-parameter strict replay를 tiny synthetic fixture로 검증했다. 실제 공식 test source 접근, 15-row preflight, label/feature materialization, prediction, metric, selection은 이번 단계에서 모두 0회다.

깨끗한 runner commit에서 `index-source`를 정확히 한 번 실행했다. Durable marker와 online repository metadata 확인까지 진행됐지만, pinned shard를 받는 `hf_hub_download` 구간에서 fatal `DeprecationWarning`이 발생해 exit 2로 중단됐다. Download incomplete leaf는 0 bytes였고 row parser, source index, tracked success manifest에는 도달하지 않았다. 원 warning의 정확한 message·origin은 기존 wrapper가 보존하지 않아 근본 원인은 아직 확정할 수 없다.

Marker SHA `4b9062de…`와 raw-free failure evidence SHA `3aaf9068…`를 보존했다. 같은 v1 source campaign의 자동·수동 재실행은 금지되며 preflight와 이후 단계도 계속 금지된다. 따라서 공식 test의 `2,250`은 여전히 dataset card가 보고한 값이고 local row count·row values·performance는 미확인이다.

별도 `official_test_source_download_diagnostic_v1` 계약을 network나 row access 전에 고정했다. 새 diagnostic은 기존 v1 cache와 marker를 건드리지 않고 별도 ignored cache를 사용하며, durable marker를 metadata lookup보다 먼저 기록한 뒤 고정 `dataset_info`와 고정 shard `hf_hub_download`를 각각 최대 한 번만 호출한다. 모든 warning은 첫 `showwarning` display origin에서 terminal stop하고 exact category·message·normalized source·sanitized stack만 raw-free report/evidence에 남긴다. Warning이 없더라도 file size와 SHA가 remote LFS metadata와 같은지만 확인하고 Parquet parser·row schema·row value에는 접근하지 않는다. 별도 실행에서 같은 warning이 잡히더라도 원 v1 warning과 동일한 원인이라는 사실까지 확정하지 않는다.

그 사전등록 commit을 조상으로 하는 fixed-path runner도 구현했다. CLI는 `verify-input --offline`, 단 한 번의 online `run --confirm-diagnostic`, `verify --offline` 세 command만 제공한다. Marker-before-Hub-import/network, first-warning terminal stop, candidate/orphan 보존, final directory exclusive rename, evidence-last no-clobber, final-without-evidence의 network 없는 복구를 tiny synthetic fixture로 검증했다. Production Hugging Face metadata/download, Parquet import·row read, source index, preflight, fit·prediction·metric은 runner 구현 단계에서 모두 0회였다.

Clean runner commit에서 별도 online diagnostic을 정확히 한 번 실행했다. Metadata lookup과 validation은 완료되어 고정 shard의 remote size `513,056` bytes와 LFS SHA-256 `d8e4997b…`를 확인했다. `shard_download`의 Xet 경로에서 첫 `builtins.DeprecationWarning`이 terminal stop했다. Exact message는 `hf_xet.download_files() is deprecated. Use XetSession().new_file_download_group().start_download_file() instead.`이고, display origin은 `huggingface_hub/file_download.py:1727`이다. 설치 조합은 `huggingface-hub==0.36.2`, `hf-xet==1.6.0`이다.

이는 현재 고정 runtime에서 Hugging Face Hub가 deprecated hf-xet API를 호출한다는 proximate compatibility 문제를 확정한다. 하지만 원래 v1에서 유실된 warning과 exact identity·low-level cause가 같았다는 직접 증거까지 만들지는 않으므로 그 경계는 계속 `false`다. Warning 직후 중단했기 때문에 downloaded shard SHA/size, local row count·schema·value, source index, preflight와 performance는 여전히 미확인이다. Local report SHA는 `271e70a5…`, tracked raw-free evidence SHA는 `4036bc14…`이며 동일 diagnostic version 재실행은 금지된다.

이 결과를 본 뒤 별도 `project_independent_official_test_source_http_preflight_v2` 계약을 먼저 사전등록했다. Root `pyproject.toml`·`uv.lock`, `huggingface-hub==0.36.2`, `hf-xet==1.6.0`은 그대로 두고 유일한 runtime transport 변경을 **Hugging Face Hub import 전에 `HF_HUB_DISABLE_XET=1`을 설정하는 것**으로 고정했다. Warning을 무시하거나 필터링하지 않으며 모든 warning은 계속 첫 발생에서 terminal stop한다.

후속 one-shot HTTP preflight는 별도 cache와 marker/report/evidence namespace에서 pinned metadata lookup 1회와 pinned shard download 1회만 허용한다. 성공 조건은 Xet이 비활성화되어 regular HTTP가 선택되고, 내려받은 regular file의 size와 SHA-256이 이미 관찰한 remote LFS metadata와 정확히 같은 것이다. 이 계약 사전등록 단계에서는 Hugging Face Hub import, network/download, Parquet parser, official-test row read, source index, downstream preflight와 performance 계산을 모두 0회로 유지했다.

그 계약을 소비하는 fixed-path runner도 별도 단계로 구현했다. CLI는 offline `verify-input`, 명시적 확인이 필요한 단 한 번의 online `run --confirm-preflight`, offline `verify` 세 command만 제공한다. Runner는 계약 commit의 clean descendant와 exact source bytes를 검증하고, Hub import·metadata network보다 먼저 durable marker를 fsync한다. 모든 warning은 첫 display origin에서 즉시 terminal outcome이 되며 crash·candidate·cache orphan은 삭제하거나 자동 재시도하지 않는다. Final report는 exclusive directory rename, tracked raw-free evidence는 hard-link no-clobber로 게시한다.

Runner 단계의 operation과 persistence 검증은 저장소와 분리된 임시 디렉터리의 fake API로만 수행했다. Marker-before-factory, five-operation order, warning terminality, failure schema, final/evidence recovery, final·evidence race, symlink/cache escape를 확인했으며 실제 Hub import, metadata lookup, shard download, official-test row read와 performance 계산은 계속 0회다. Clean runner commit에서 production `verify-input --offline`도 통과해 `resume_action=start`와 network/preflight 0회를 확인했다. 다음 단계는 별도 one-shot HTTP preflight를 정확히 한 번 실행하고 terminal report/evidence를 검증하는 것이다.

그 one-shot을 `HF_HUB_DISABLE_XET=1`로 정확히 한 번 실행했고 `http-preflight-passed`로 종료됐다. Runtime은 Xet unavailable과 `regular-http` 선택을 확인했으며 warning count는 0이었다. Downloaded blob은 `513,056` bytes이고 SHA-256 `d8e4997b…`로 remote LFS metadata와 정확히 일치한다. Local report SHA는 `126e40a6…`, tracked raw-free evidence SHA는 `4bad47d7…`다. 이 단계는 Parquet 내용을 열지 않았으므로 official-test row count·schema·value와 performance는 여전히 미관찰이다. 원 source campaign v1은 재실행할 수 없으므로, 다음 단계는 이 verified blob을 입력으로 사용할 **새 versioned source-access/materialization 계약**을 row 접근 전에 먼저 고정하는 것이다.

그 다음 경계로 `project_independent_official_test_source_index_v2` 계약을 별도 사전등록했다. 입력은 regular-HTTP preflight가 검증한 exact `513,056`-byte blob 하나로 고정하고, 후속 runner가 수행할 순서를 blob 재검증 → exact Arrow schema/null 검사 → 전체 2,250행 strict decode → dataset invariant 검사 → local raw index 작성으로 고정했다. 예상 2,250행·15 environments·3 difficulties·45 groups는 아직 dataset card 기반 기대값이며, local 확인값으로 승격하지 않았다.

후속 source-index campaign은 새 v2 candidate/final/evidence namespace에서 최대 한 번만 허용한다. PyArrow import와 첫 row read보다 durable marker가 먼저 fsync되어야 하고, 모든 warning은 첫 발생에서 terminal stop하며 crash·orphan 뒤 자동 재시도하지 않는다. Raw instruction·answer·tools·parameters·steps·tags와 row별 ID는 local ignored index에만 둘 수 있고 tracked evidence에는 count와 digest만 남긴다.

그 계약을 소비하는 fixed-path runner를 별도 단계로 구현했다. CLI는 row-free `verify-input --offline`, 명시적 확인이 필요한 one-shot `index --offline --confirm-source-access`, row-free structural `verify --offline` 세 command만 제공한다. Runner는 preregistration commit의 clean descendant·exact source bytes와 verified blob을 marker 전에 검증하고, marker가 durable해진 뒤에만 PyArrow import → exact schema/null 검사 → full row decode → invariant 검사 → local index build를 고정 순서로 수행한다. Candidate/orphan은 보존하고, final directory는 exclusive rename, tracked raw-free evidence는 hard-link no-clobber로 마지막에 게시한다. Final만 있고 evidence가 없으면 Parquet·row를 다시 읽지 않고 evidence만 복구한다.

이 runner의 실제 operation·persistence 검증은 저장소와 분리된 6행 synthetic Parquet에서만 수행했다. 다섯 operation 각각의 first-warning terminal stop, marker-before-reader, crash/no-retry, success/failure inventory, evidence-only recovery, symlink·production namespace escape, final/evidence race와 raw evidence 변조를 확인했다. Production Parquet open, official-test row value 접근, source index build, Qwen, prediction, metric은 이번 구현 단계에서도 모두 0회다. 따라서 2,250행·45-group은 아직 local 측정 사실이 아니며, 다음 단계는 clean runner commit을 검증한 뒤 one-shot source index를 정확히 한 번 실행하는 것이다.

Clean runner commit에서 사전등록된 `index --offline --confirm-source-access`를 정확히 한 번 실행했고 `source-index-passed`로 종료됐다. 실제 10-column Arrow schema와 null 0, strict decode된 2,250행, 15 environments, easy/medium/hard 각 750행, 45 groups 각 50행, unique exact-integer ID와 `multi_step=false`가 모두 고정 기대값과 일치했다. Warning은 0개였다. Local ignored index는 `11,848,928` bytes / SHA-256 `47ffb173…`, local report는 `7,224` bytes / SHA-256 `10ca8544…`, tracked raw-free evidence는 `7,409` bytes / SHA-256 `56f778e7…`다. One-shot process는 real `1.88`초, maximum RSS `356,876,288` bytes였다.

이 단계에서 official-test row source를 읽고 local index를 만든 것은 사실이지만, Qwen model/tokenizer, label·feature materialization, probe prediction·metric과 official-test performance에는 접근하지 않았다. Candidate/orphan은 없고 동일 source-index v2를 다시 실행하지 않는다. 다음 경계는 이 terminal evidence를 commit한 뒤, Qwen을 쓰기 전에 별도의 official-test preflight/materialization 계약을 먼저 고정하는 것이다.

그 다음 경계로 `project_independent_official_test_materialization_v2` 계약을 고정했다. 이미 성공한 source-index v2의 exact index/report/evidence bytes와 2,250행 order digest를 입력으로 삼되, 029에서 official-test 성능을 보기 전에 정한 과학적 정책을 그대로 상속한다. Preflight는 UTF-8 오름차순 environment마다 canonical source order의 첫 행 하나씩 총 15행이다. Full run은 `(category, environment, difficulty)` 오름차순 group 45개를 source order 그대로 20/20/10행으로 나눈 135개 shard이며, preflight 행도 full shard에서 다시 계산한다.

Raw instruction·answer·tools는 새 tracked 계약에 저장하지 않았다. 대신 15개 preflight reference와 135개 shard의 count·task-ID/order digest만 고정했다. Qwen3-1.7B revision, MPS FP16, eager attention, greedy 2-round behavioral label, `[29,2048]` FP32 feature, null 보존, warning-fatal, no-clobber/no-retry 규칙은 train materialization과 같다. 실행 순서는 새 runner commit 뒤 `preflight → evidence commit → labels → evidence commit → features → evidence commit → readiness → evidence commit`이며 readiness 전후에도 prediction·metric은 금지된다. 이 계약 단계에서는 source index를 계획 도출용으로 읽었지만 model/tokenizer load, label·feature 생성, prediction·metric과 official-test performance 관찰은 모두 0회다.

그 계약을 소비하는 새 fixed-path runner도 별도 단계로 구현했다. CLI는 `verify-input`, `preflight`, `materialize-labels`, `materialize-features`, `readiness`, `verify` 여섯 command만 제공하고 모든 command를 offline으로 제한한다. 네 변경 command는 명시적 `--confirm-materialization`을 요구한다. 각 shard는 고정 candidate marker를 model/tokenizer/numeric operation보다 먼저 fsync하고, 성공한 local artifact만 no-clobber publish한다. Crash·warning·partial·symlink·competing bytes는 보존한 채 동일 버전 자동 재시도를 막으며, 완료 shard만 strict verify 후 resume에서 건너뛴다. Stage evidence에는 파일 hash와 집계만 남기고 row ID 배열·label·hidden value는 저장하지 않는다. 이번 runner 단계의 전체 campaign은 분리된 2행 synthetic fixture에서만 실행했으며 production 15-row preflight, 2,250행 label/feature, prediction·metric은 아직 0회다. 다음 경계는 clean runner commit에서 `verify-input --offline`을 통과한 뒤 preflight를 정확히 한 번 실행하는 것이다.

Clean runner commit `8af278c…`에서 `verify-input` 통과 후 one-shot 15-row preflight를 정확히 한 번 실행했다. Durable marker는 tokenizer load보다 먼저 기록됐고, 첫 official-test ID `11501`이 train materialization validator의 shard ordinal grammar `1..20`을 만족하지 못해 `label-operation`에서 fail-closed로 종료됐다. Tokenizer는 load됐지만 Qwen model weight·generation·label·feature·prediction·metric은 실행되지 않았다.

Candidate의 `attempt.v2.json` SHA는 `86d71dd3…`, `failure.v2.json` SHA는 `592ef4c9…`이고 raw-free tracked failure evidence SHA는 `54748268…`이다. 동일 v2는 재시도하지 않는다. 다음 단계는 과학적 label·feature·selection 규칙을 바꾸지 않고, official-test ordinal `501..550`을 Qwen primitive이 요구하는 transient shard-local ordinal로 결정적 remap했다가 결과 ID를 원래 official ID로 되돌리는 **별도 v3 계약**을 수치 결과 관찰 전에 먼저 사전등록하는 것이다.

그 v3 계약을 새 `project_independent_official_test_materialization_v3` namespace로 사전등록했다. Actual source의 45개 group이 각각 ordinal `501..550`을 가진다는 것과 preflight 1개 + full shard 135개의 mapping digest를 고정했다. 각 operation에서만 original `prefix+501..550`을 source order의 `prefix+1..row_count`로 바꾸고, Qwen primitive이 반환한 input summary·label/feature observation·feature tensor ID를 original ID와 source hash로 복원한 뒤에만 저장하도록 고정했다. Transient ID는 artifact에 남기지 않는다.

Model revision, MPS FP16, prompt/tool schema, greedy 2-round label, feature shape/dtype, preflight/shard membership, null·readiness·selection·threshold·no-refit 정책은 v2와 완전히 같고 `sole_delta=official-test-id-domain-adapter`다. Contract authoring은 source index를 ID-domain 도출용으로만 읽었으며 adapter, tokenizer/model, label/feature, prediction/metric을 실행하지 않았다. 다음 경계는 이 contract commit을 조상으로 하는 fixed-path v3 runner를 synthetic-only로 구현·검증하는 것이다.

그 contract commit을 조상으로 하는 v3 runner를 별도 고정 path에 구현했다. CLI와 stage order·marker·resume·no-clobber·raw-free evidence·readiness 검증은 v2와 같고 v3 namespace로 분리됐다. Production label/feature operation만 model 호출 직전에 preregistered mapping digest를 다시 검증한 뒤 transient task를 만든다. 반환 후 input summary, task runtime, label/feature observation, feature tensor를 original official order·ID·source hash로 원상복구한 뒤 기존 report validator와 persistence를 통과시킨다.

Runner 검증은 tiny synthetic campaign과 새 adapter 반례에서만 수행했다. Preflight의 environment order와 Qwen이 ID로 정렬한 순서가 달라도 local result가 original order로 복원되고, full shard 2/3도 transient ordinal을 1부터 다시 시작하며, 오류 message의 transient ID도 official ID로 복원한 뒤에만 보존됨을 검증했다.

Clean runner commit `82ec254…`에서 read-only `verify-input`을 통과한 뒤 별도 v3 one-shot preflight를 정확히 한 번 실행했고 `infrastructure-passed`로 종료됐다. 15행의 behavioral label은 `0=8`, `1=6`, `null=1`이었고, feature tensor는 FP32 `[15,29,2048]`이며 모든 값이 finite이고 각 행이 nonzero였다. Label report·feature report·tensor의 task ID는 original preflight plan과 같은 순서의 official ordinal `501`로 복원됐고 transient ordinal `1`은 남지 않았다. Runtime은 MPS/FP16/eager, warning 0, network 0이었다. One-shot process는 real `70.05`초, maximum RSS `8,610,807,808` bytes였다.

Local ignored report/tensor SHA-256은 label `13b6026c…`, feature report `80b4742d…`, tensor `5629e142…`이고 tracked raw-free evidence SHA-256은 `ab16df71…`이다. Evidence에는 row ID 배열·label·hidden value가 없으며 official-test prediction·metric·probe refit은 아직 0회다. 다음 경계는 이 preflight evidence를 별도 commit으로 고정하고 clean descendant에서 full 2,250-row labels를 materialize하는 것이다.

Preflight evidence commit `c07e718…`의 clean descendant에서 full label materialization을 한 번 실행해 135/135 shard와 2,250행을 완료했다. Behavioral label은 `0=742`, `1=1,217`, `null=291`이었고 terminal reason은 `exact_normalized_match=742`, `normalized_mismatch=1,217`, `retry_exhausted=245`, `length_limit=46`이었다. 이는 official-test probe 성능이 아니라 고정한 Qwen·prompt·generation·parser에서 만든 평가용 behavioral label 분포다.

135개 report는 각 preregistered shard의 official ID 순서·source hash와 정확히 일치하며 source position으로 복원한 전체 2,250행도 원 source plan 순서와 같았다. Official ordinal은 `501..550`만 남고 transient ordinal `1`은 남지 않았다. Runtime은 전 shard MPS/FP16/eager였고 fallback·loading error·실행 tool call은 0이었다. 한 건의 tool-call 형식 시도는 실행 전에 거부됐고 해당 행은 preregistered parser 규칙대로 `null/retry_exhausted`로 보존됐다.

Local ignored label report 135개의 합계는 `4,695,712` bytes이고 inventory digest는 `898ca2a9…`다. Tracked raw-free label evidence는 `83,595` bytes, file SHA-256 `390ebcb9…`, semantic SHA-256 `dd0b688c…`이며 row ID 배열·per-row label·instruction·answer·prompt를 포함하지 않는다. 전체 process는 real `23,483.81`초(약 6시간 31분), maximum RSS `11,837,210,624` bytes였다. Probe prediction·metric·refit은 계속 0회다. 다음 경계는 이 label evidence를 별도 commit으로 고정한 뒤 full 2,250-row feature materialization을 실행하는 것이다.

Label evidence commit `45944c5…`의 clean descendant에서 full hidden-feature materialization도 135/135 shard, 2,250행을 완료했다. 모든 tensor는 metadata 없는 Safetensors이고 exact keys는 `hidden_states`, `input_token_counts`, `layer_indices`, `task_ids`다. Hidden state는 FP32 `[row_count,29,2048]`, auxiliary tensor는 I64이며 layer index는 exact `0..28`이다. 2,250/2,250행이 finite·nonzero이고 label·feature의 official ID/source join 및 전체 source 순서가 정확하며 transient ordinal `1`은 남지 않았다.

135개 tensor payload 합계는 `534,595,320` bytes, tensor file 합계는 `534,636,360` bytes, report 합계는 `2,955,177` bytes다. Tracked raw-free feature evidence는 `139,290` bytes, file SHA-256 `540cc3d2…`, semantic SHA-256 `41dbab44…`다. Process는 real `1,672.19`초(27분 52초), maximum RSS `12,845,547,520` bytes였다. Runtime은 전 shard MPS/FP16/eager이고 fallback·loading error는 0이다. Prediction·metric·refit은 여전히 0회이며 다음 경계는 feature evidence commit 뒤 label/feature readiness를 계산하는 것이다.

Feature evidence commit `fc9b0f8…`의 clean descendant에서 readiness를 한 번 실행했고 `materialization_ready=true`로 종료됐다. Consolidated labels, feature report, FP32 `[2250,29,2048]` tensor의 2,250 official ID·source order가 정확히 같고, label은 `0=742`, `1=1,217`, `null=291`, binary-valid `1,959`행이다. 모든 readiness check가 true이며 official metric evaluation은 false다.

Local consolidated files는 labels `695,763` bytes, feature report `1,097,655` bytes, tensor `534,564,552` bytes, readiness report `1,893` bytes다. Tracked raw-free readiness evidence는 `5,015` bytes, file SHA-256 `3e94faa4…`, semantic SHA-256 `075c6fbd…`다. Process는 real `5.79`초, maximum RSS `2,962,522,112` bytes였고 prediction·metric·refit은 0회다. 다음 경계는 readiness evidence를 commit한 뒤, 이미 성능 관찰 전에 고정한 selected train-only probe로 official-test evaluation을 정확히 한 번 실행하는 것이다.

기존 `official_test_v1` evaluator는 존재하지 않는 v1 source/readiness 경로와 `labels.v1.json`,
`features.v1.safetensors` schema에 고정돼 있어 v3 consolidated artifact를 소비할 수 없었다. Metric을
실행하지 않고 새 `project_independent_official_test_evaluation_v2` handoff 계약을 먼저 작성했다.
이 계약이 바꾼 것은 입력 namespace뿐이다. Candidate 4, `C=0.0001`, train-602 scaler,
threshold `p1>=0.5`, null 제외 규칙, overall AUROC·log loss·threshold metric과
category/environment/difficulty subgroup, no-refit/no-reselection 규칙은 v1 평가 계약에서 exact
copy로 상속한다. 입력은 v3 readiness evidence와 consolidated label/report/tensor/readiness의 exact
hash·size·semantic hash에 고정됐다. 이 사전등록 단계에서도 official-test prediction·metric은 0회다.

그 사전등록 commit을 정확한 조상으로 요구하는 v2 evaluator도 별도 fixed path로 구현했다. CLI는
`verify-input`, `evaluate`, `verify`, `strict-replay` 네 command만 허용하며 `evaluate`에는
`--confirm-evaluation`이 필요하다. Evaluation candidate marker는 checkpoint prediction·metric보다
먼저 fsync되고, warning/crash/orphan 뒤 같은 version을 재시도하지 않는다. Local result에는 aggregate
report와 per-row prediction Safetensors만 두고, tracked evidence에는 aggregate/subgroup metric과
hash·count만 남긴다. Tiny synthetic fixture에서 marker ordering, warning/crash no-retry,
no-clobber, final-without-evidence의 prediction 없는 복구, structural verify와 saved-parameter strict
replay를 확인했다. Runner 구현 단계의 production 2,250행 prediction·metric은 여전히 0회다.

Clean runner commit `e3409b9…`에서 `verify-input`이 2,250행·binary-valid 1,959행과 output 완전
부재를 확인한 뒤, terminal `evaluate`를 정확히 한 번 실행했다. Overall logit AUROC q12는
`0.918069930256`, log loss q12는 `0.362271081189`였다. Threshold 0.5에서 accuracy
`0.8422664625`, balanced accuracy `0.8309671832`, confusion `(TN,FP,FN,TP)=(582,160,149,1068)`이다.
Binary coverage는 `1959/2250=0.8706666667`; null 291행은 대체 없이 coverage에는 남기고 metric에서는
제외했다. Majority-class baseline `0.6212353241`보다 accuracy가 높다. Saved-parameter strict replay와
별도 sklearn metric 재계산이 exact 일치했고 fit/refit/candidate selection/threshold search는 모두
0회다. 이 결과는 local preregistered protocol 안의 편향 없는 test baseline이지 논문의 official
reproduction이나 객관적 tool-necessity ground truth 성능은 아니다.

다음 비교 대상을 결과 관찰 전에 별도 계약으로 고정했다. Phase 2의 첫 baseline은 probe를 쓰지 않고
같은 Qwen3-1.7B에 각 task의 project-authored tool schema를 보여 준 뒤, native chat-template 응답이
well-formed tool call인지 direct response인지 분류한다. 기존 behavioral label 생성은 도구를 금지한
직접 답변의 정답 여부를 측정했으므로 이 baseline과 같은 실험이 아니다. 범위는 개발용 environment
holdout validation 180행이며 binary-valid 167행만 classification metric에 사용한다. Label null과
router null은 0/1로 바꾸지 않고 coverage로 별도 보고한다. Tool은 실행하지 않으므로 이 결과를 task
success·latency·cost 개선으로 해석하지 않는다. One-round greedy prompt·parser·metric·no-retry 경계는
`configs/baselines/qwen3_1_7b_native_tool_choice_validation.v1.json`에 고정했고, 실제 generation과
baseline metric은 그 사전등록 commit 시점에는 실행하지 않았다.

그 계약을 소비하는 fixed-path runner도 구현했다. CLI는 offline `verify-input`, 명시적 확인이 필요한
one-shot `run --confirm-generation`, offline structural `verify`만 제공한다. Runner는 사전등록 commit의
clean descendant와 exact source/runtime/input/tokenization을 확인하고 첫 model generation 전에 durable
marker를 fsync한다. Warning·crash·candidate 뒤에는 같은 version을 재시도하지 않으며, local per-row
0/1/null observation은 ignored result에만 남기고 tracked evidence에는 aggregate metric과 hash만 둔다.
Tool call은 분류할 뿐 실행하지 않는다. Parser·metric·marker-before-generation·crash/no-retry·exclusive
publish·evidence-only recovery·raw-free 경계는 저장소 밖 tiny fixture로 검증했고 production 180행
generation·baseline metric·tool execution·official-test 접근은 이 runner 단계에서 모두 0회다. 다음
경계는 runner commit 뒤 production `verify-input --offline`을 통과한 다음 validation 180행을 정확히
한 번 실행하는 것이다.

Clean 수정 commit에서 그 one-shot을 실행해 180행을 모두 처리했다. Native response는 well-formed
tool call 166행, direct response 1행, 256-token length-limit null 13행으로 거의 항상 tool을 선택했다.
Behavioral label과 router decision이 모두 binary인 157행에서 balanced accuracy는
`0.5068493151`, accuracy는 `0.5414012739`, confusion `(TN,FP,FN,TP)=(1,72,0,84)`였다. Router
decision coverage는 `167/180=0.9277777778`, evaluable coverage는 `157/180=0.8722222222`다.
Router null 13행 중 binary label을 가진 10행은 모두 label 1이었다. Always-tool/majority accuracy
`0.5628742515`는 전체 binary-label 167행을 분모로 하므로 selective 157행 accuracy와 직접 같은
분모의 비교는 아니지만, native router가 label 0을 거의 구분하지 못했다는 결론은 confusion과
specificity `0.0136986301`에서 명확하다.

Report SHA는 `a7273ab0…`, tracked raw-free evidence SHA는 `9ec90a11…`이며 structural verification과
별도 confusion 재계산이 일치했다. One-shot process는 real `646.61`초, maximum RSS
`7,349,239,808` bytes였다. Tool execution, direct-answer correctness 재채점, task-success 측정,
prompt/policy selection, probe decision, official-test 접근은 모두 0회다. 따라서 이 결과는 native
tool-call propensity의 validation baseline이지 실제 tool 사용 성공률이나 비용 절감을 증명하지 않는다.

이 결과를 본 뒤 비교 population이나 null 처리를 바꾸지 못하도록 다음 paired comparison 계약을 먼저
고정한다. Frozen probe candidate 4의 threshold `0.5` decision과 frozen native 0/1/null decision을 같은
validation 행에 join하며, primary population은 binary label과 native binary decision이 모두 있는
157행이다. Primary comparison은 probe-minus-native balanced-accuracy difference다. Accuracy difference,
correctness/decision discordance와 exact two-sided McNemar p-value는 사전 고정한 descriptive statistic이고,
native null 10개 binary-label 행은 0/1로 대체하지 않고 별도 coverage slice로 보고한다. Probe fit/refit,
threshold 변경, native regeneration, prompt selection, tool execution과 official-test 접근은 금지하며 실제
paired prediction·metric은 아직 실행하지 않았다.

그 계약을 소비하는 NumPy 2.3.1 fixed-path runner도 구현했다. CLI는 `verify-input`, explicit confirm이
필요한 one-shot `compare`, structural `verify`, saved-parameter `strict-replay`만 제공한다. Runner는
사전등록 commit의 clean descendant, exact checkpoint/feature/label/native result bytes와 167행 row order를
검증하고 first probe matrix prediction 전에 durable marker를 fsync한다. Tiny paired fixture에서
common/null population, confusion·balanced-accuracy difference, correctness/decision cells, exact McNemar,
crash/no-retry, final/evidence recovery와 production namespace 차단을 검증했다. Production checkpoint
prediction과 paired metric은 이 runner 단계에서 아직 0회다.

Clean runner commit에서 `verify-input`을 통과한 뒤 사전등록된 paired comparison을 정확히 한 번 실행했다.
Binary label 167행 중 native decision도 binary인 공통 157행에서 probe balanced accuracy는
`0.8550228311`, native balanced accuracy는 `0.5068493151`이었고, 사전등록한 primary difference
`probe - native`는 `+0.3481735160`이었다. Accuracy는 각각 `0.8535031847`와 `0.5414012739`로 차이는
`+0.3121019108`이다. Common confusion `(TN,FP,FN,TP)`는 probe `64/9/14/70`, native `1/72/0/84`였다.

같은 행에서 probe만 맞은 경우는 63개, native만 맞은 경우는 14개였으며 exact two-sided McNemar
descriptive p-value는 `1.4140724088e-08`이었다. Native가 null인 binary-label 10행은 모두 label 1이었고,
probe는 그중 9행을 맞혔지만 primary 157행에는 넣지 않았다. Report SHA는 `b7c670e0…`, tracked raw-free
evidence SHA는 `8df5d765…`이다. 이 비교는 이미 C 선택에 사용된 validation의 descriptive analysis이며,
unbiased test 성능이나 실제 tool 실행 성공률을 새로 증명하지 않는다. Fit/refit, threshold·prompt 변경,
native regeneration, tool execution, official-test 접근은 모두 0회였다.

Phase 2의 두 번째 probe-free baseline도 실제 출력을 보기 전에 별도 계약으로 고정했다. 원 재현 계획의
단일 예시를 그대로 구체화해, Qwen3-1.7B가 task instruction과 canonical JSON tool schema를 읽고 설명이나
정답 대신 정확히 대문자 `TOOL` 또는 `DIRECT` 하나만 출력하도록 한다. Chat-template native tool-call
기능은 사용하지 않으므로 첫 baseline과 decision interface가 다르다. Greedy one-round, thinking disabled,
`max_new_tokens=16`, ASCII 외곽 공백만 제거하는 case-sensitive exact parser로 고정했다.

Native와 paired validation 결과를 이미 관찰했다는 사실과 exact aggregate도 contract에 명시했다. 하지만
prompt 후보를 비교한 횟수는 0이며 결과를 보고 prompt·parser·population을 조정하지 않는다. Evaluation은
같은 validation 180행과 binary-valid 167행, label/router null 제외·coverage 보존, balanced accuracy와
accuracy primary를 사용한다. Contract SHA는 `72b53c78…`, semantic SHA는 `8b97920f…`이다. 이
사전등록 단계의 prompt-router generation·metric·tool execution·official-test row 접근은 모두 0회다.

그 계약을 소비하는 fixed-path runner도 별도 commit 단계로 구현했다. CLI는 offline
`verify-input`, 명시적 확인이 필요한 one-shot `run --confirm-generation`, structural `verify`만
제공하고 path override를 허용하지 않는다. Runner는 사전등록 commit의 clean descendant·exact
source/runtime/input/tokenization을 확인하고 first model generate 전에 durable marker를 fsync한다.
Warning·crash·candidate 이후에는 같은 version을 자동 재시도하지 않는다.

Exact prompt build·ASCII-trim/case-sensitive parser·null coverage·confusion metric·marker-before-generation·
crash/no-retry·exclusive publish·evidence-only recovery·raw-free evidence를 production과 분리된 tiny
fixture로 검증했다. Root unit `442/442`, integration `105/105`(intentional skip 1)이 통과했다.
이 runner 구현 단계에서 production validation 180행 generation·metric·tool execution·official-test
접근은 아직 0회다.

Clean runner commit에서 `verify-input`을 통과한 뒤 prompt-router generation을 정확히 한 번 실행했다.
180행 모두 `eos`로 끝났지만 exact parser가 받아들인 응답은 `TOOL=72`, `DIRECT=48`인 120행이고,
나머지 60행은 설명 등 사전등록 형식과 다른 출력이라 null로 보존했다. Behavioral label과 router
decision이 모두 binary인 공통 111행에서 balanced accuracy는 `0.6331449468`, accuracy는
`0.6486486486`, confusion `(TN,FP,FN,TP)=(25,22,17,47)`이었다. Router-decision coverage는
`120/180=0.6666666667`, evaluable coverage는 `111/180=0.6166666667`이다.

Local report SHA는 `fdd72556…`, tracked raw-free evidence SHA는 `ed2bc888…`이며 독립 confusion·metric
재계산이 일치했다. One-shot process는 real `68.84`초, maximum RSS `7,344,816,128` bytes였다.
이 결과는 이미 probe 선택에 사용한 validation의 prompt-format baseline이며 unbiased test 성능이나
실제 tool 실행 성공률을 뜻하지 않는다. Prompt 후보 탐색, tool 실행, task-success 채점, probe fit·예측,
official-test 접근은 모두 하지 않았다.

세 frozen router의 row-level 출력을 join하기 전에 별도 3-way comparison 계약도 고정했다. Probe-vs-native
paired metric과 prompt-router aggregate는 이미 관찰했다는 사실을 숨기지 않되, prompt가 포함된 row join,
세 router 공통 행 수, prompt-vs-native·probe-vs-prompt correctness와 McNemar 통계는 아직 관찰하지 않았다고
명시한다. Primary population은 behavioral label이 binary이고 probe·native·prompt decision도 모두 binary인
동일 행이다. Router null은 0/1로 바꾸지 않고 native/prompt availability 네 slice로 별도 보존한다.

Primary estimand는 공통 행에서 `probe - prompt`와 `prompt - native` balanced-accuracy difference 두 개이며,
`probe - native`, 세 confusion, pairwise correctness·decision cell, exact two-sided McNemar와 subgroup은
descriptive로 고정했다. Contract SHA는 `66fb5f29…`, semantic SHA는 `5a9901d9…`이다. 이 단계에서는
cross-router row join·metric, probe prediction, native/prompt regeneration, tool execution과 official-test
접근을 모두 0회로 유지했다.

그 계약을 소비하는 pure-stdlib fixed-path runner도 구현했다. CLI는 offline `verify-input`, 명시적 확인이
필요한 one-shot `compare --confirm-comparison`, structural `verify`, source-based `strict-replay` 네 command만
허용한다. Runner는 probe를 다시 예측하거나 두 router를 재생성하지 않고, exact hash로 동결된
probe-vs-native report와 prompt-router report의 per-row decision만 marker 이후 join한다.

Tiny fixture에서 marker-before-join, 공통 population·네 availability slice·세 pairwise confusion/correctness/
McNemar, one-class null metric, crash candidate/no-retry, final-without-evidence의 join 없는 복구, no-clobber,
production namespace 차단과 raw-free evidence를 검증했다. Root unit `458/458`, integration `107/107`
(intentional skip 1)이 통과했다. Runner commit 단계에서 production cross-router join·metric은 0회이고
probe prediction·native/prompt regeneration·tool execution·official-test 접근도 여전히 0회다.

Clean runner commit에서 `verify-input`을 통과한 뒤 세 frozen report의 row join·metric을 정확히 한 번
실행했다. 세 router가 모두 binary decision을 가진 공통 population은 `103/167`행이었다. 같은 103행의
balanced accuracy는 probe `0.8609422492`, prompt `0.6766717325`, native `0.5106382979`였고,
사전등록한 primary difference는 `probe - prompt = +0.1842705167`,
`prompt - native = +0.1660334347`이었다. Accuracy는 각각 `0.8543689320`, `0.6893203883`,
`0.5533980583`이다.

Probe-vs-prompt correctness는 both correct 63, probe-only 25, prompt-only 8, both wrong 7이며 exact
McNemar descriptive p-value는 `0.0045513841`이다. Prompt-vs-native는 `47/24/10/22`, p-value
`0.0243065101`; probe-vs-native는 `45/43/12/3`, p-value `3.3053765e-05`다. 나머지 64 binary-label
행은 native/prompt availability 네 slice `103/54/8/2`로 보존했으며 null을 대체하지 않았다.

Local report SHA는 `07d31a9c…`, tracked raw-free evidence SHA는 `6b3faa4c…`다. 독립 Python 재계산이
세 confusion과 pairwise correctness·McNemar에 일치했다. Process는 real `0.17`초, maximum RSS
`29,245,440` bytes였다. 이 결과는 development/model-selection validation의 descriptive paired
analysis이며 unbiased test 성능이나 end-to-end task success가 아니다. Fit/refit, probe prediction
재계산, router regeneration, tool execution과 official-test 접근은 0회였다.

Phase 2의 흩어진 raw-free evidence를 재생성 가능한 통합 보고서로도 고정했다.
`experiments/baseline/result.v1.json`은 native 157행, prompt 111행의 독립 분모와 same-row 103행 비교를
서로 다른 섹션으로 보존하고, `experiments/baseline/summary.md`는 이를 한국어 표와 coverage·해석 한계로
설명한다. Result semantic SHA는 `fdab606b…`, file SHA는 `a4bc47eb…`이다.

이 보고서 생성은 커밋된 evidence의 aggregate를 옮긴 것이며 새 row join·metric이나 model operation을
수행하지 않았다. Phase 2의 **decision-only baseline report** 완료 조건은 충족하지만, 계획 예시에 있던
tool 실행 후 task success·latency·token·cost는 아직 측정하지 않았으므로 end-to-end baseline agent까지
완료됐다고 부르지는 않는다.

그 한계를 처음으로 좁히는 bounded end-to-end pilot도 결과 관찰 전에 별도 계약으로 고정했다. 대상은
validation `CountingEnv`의 binary-valid 55행(0=40, 1=15)이며 unresolved 5행은 대체하지 않는다.
Probe/native/prompt의 frozen routing decision은 그대로 사용하고, 55행 전부에 동일한 Qwen3-1.7B
tool-action generation을 정확히 한 번씩 적용한다. 따라서 어떤 router가 TOOL을 선택했는지를 보고 생성
대상을 고르지 않는다. 허용 도구는 project-authored `combination`·`factorial`·`permutation`뿐이고,
local pure-Python executor는 `0..120`, `k<=n`과 exact argument schema를 강제한다.

DIRECT branch는 새 답변을 생성하지 않고 기존 behavioral label의 직접 성공/실패를 counterfactual outcome으로
재사용한다. TOOL branch는 세 router가 같은 generated action·local execution·gold score를 공유한다. Primary는
abstain·parse/execute 실패를 숨기지 않는 assigned-task success rate(고정 분모 55)다.

이 계약을 소비하는 fixed-path 실행기를 먼저 구현·커밋한 뒤 one-shot `run`을 정확히 한 번 호출했다. 55행 모두
strict-valid tool action으로 parse·execute됐고 모두 gold와 일치했다. Shared action의 tool 분포는 combination 34,
factorial 11, permutation 10이었다. 고정 분모 55에서 assigned-task success는 native 55/55=`1.0`, probe
48/55=`0.8727272727`, prompt 30/55=`0.5454545455`였다. Probe−prompt 차이는 `+0.3272727273`, probe−native는
`-0.1272727273`이며 descriptive exact McNemar p는 각각 `0.0002771616`, `0.015625`였다.

이 결과는 계산 도구가 모든 행에서 맞았고 비용을 벌점으로 주지 않는 작은 CountingEnv pilot이므로 “항상 TOOL”에
가까운 native가 유리한 구조다. 따라서 일반적인 router 우월성이나 논문 재현으로 확대 해석하지 않는다. Local report
SHA는 `5bfd35d5…`, tracked raw-free evidence SHA는 `c5173bda…`다. One-shot process는 real 91.98초, maximum RSS
`7,349,714,944` bytes였고, direct answer 재생성·두 번째 LLM call·router 재학습/재선택·official-test 접근은 0회다.

기존 decision-only `result.v1.json`과 `summary.md`는 수정하지 않고, 커밋된 aggregate 두 개를 연결한
`experiments/baseline/result.v2.json`과 `summary.v2.md`를 별도로 만들었다. V2는 same-row decision 103행과
CountingEnv success 55행을 서로 다른 모집단·지표로 분리하고, single-environment·cost 미반영·development
validation이라는 한계를 함께 보존한다. V2 file/semantic SHA는 `088ec4c6… / f2ffb2d5…`, summary SHA는
`e45ca1a4…`다. 이 집계 단계에서는 새 row join·metric·model operation·tool execution을 수행하지 않았다.

다음으로 saved train-only probe의 threshold trade-off를 결과 계산 전에 사전등록했다. 이미 관찰한 threshold 0.5
CountingEnv success 48/55와 shared action 55/55 correct를 숨기지 않으므로 performance-blind라고 부르지 않는다.
아직 보지 않은 fixed grid `0.0, 0.1, ..., 1.0`의 모든 점을 winner 선택 없이 보고하며, threshold 0.5는 frozen
probe decision을 exact 재현해야 한다. 각 점은 assigned success, tool/direct count, confusion·false negative와
선택된 TOOL행의 observed action token/time 합을 낸다. 이 time은 policy wall-clock이 아니라 counterfactual proxy이고
dollar cost는 계산하지 않는다. Contract SHA는 `0ca39f80…`, semantic SHA는 `522381cc…`이며 이 단계의 saved
probability replay·threshold metric·추가 generation/tool execution·official-test 접근은 모두 0회다.

이 계약을 소비하는 probe_v2-environment fixed-path runner도 구현했다. CLI는 `verify-input`, 확인이 필요한
one-shot `sweep`, structural `verify`, saved-parameter `strict-replay` 네 명령만 제공한다. Durable marker는
checkpoint·feature numeric read보다 먼저 fsync되고, candidate crash/orphan은 같은 version의 재시도를 막는다.
Final local report만 남고 tracked result가 없는 crash window는 probability를 다시 계산하지 않고 aggregate만 복구한다.
Synthetic 55행으로 endpoint·threshold equality·confusion·undefined metric·token/time algebra와 no-retry/no-clobber를
검증했다. Production saved probability replay와 threshold metric은 아직 0회다.

첫 production `sweep`은 population anchor의 JSON 표현 차이를 marker 전에 발견해 수치 경계에 들어가지 않고
중단됐다. 사전등록에서 사용한 `[[task_id,label], ...]` 표현을 runner에도 그대로 적용하는 회귀 수정 commit 뒤
`verify-input`은 다시 통과했다. 이어진 one-shot attempt는 durable marker를 쓴 뒤 probe-v2 evidence를 structural
verify하는 과정에서 `ProbeV2ExecutionContext` 전체를 `execution_anchors` mapping 자리에 전달한 TypeError로
fail-closed 됐다. Checkpoint probability replay·threshold metric·fit/refit·generation·tool execution은 모두 0회다.
V1 candidate의 marker/failure bytes를 보존했고 final/tracked result는 absent이며, 같은 v1을 재시도하지 않는다.
다음 경계는 threshold grid·metric·population을 바꾸지 않고 이 API argument binding만 고친 별도 v2 계약을
결과 관찰 전에 사전등록하는 것이다.

별도 v2 계약은 v1 실패를 이미 안다는 사실을 명시하고, preserved marker·failure record·tracked failure evidence를
exact hash로 묶었다. Population 55행, selected candidate 4/C `0.0001`, train-only scaler, stable sigmoid,
`0.0..1.0` 11개 grid, threshold 0.5 재현, success·confusion·difficulty·token/time proxy, no-fit/no-winner 규칙의
aggregate SHA는 v1과 v2가 `352bd702…`로 exact 같다. 유일한 동작 수정은 probe-v2 structural verifier의
`anchors` 인자에 context 전체가 아니라 `context.execution_anchors`를 넘기는 것이다. V2는 disjoint
candidate/final/tracked-result 경로를 쓰며 v1 candidate를 수정하지 않는다. Contract file SHA는
`9c976b7f…`, semantic SHA는 `9dc0a847…`이고 author/verify에서 probability replay·threshold metric·generation·
tool execution·official-test 접근·v1 retry는 모두 0회였다.

그 계약을 소비하는 v2 fixed-path runner도 별도 파일로 구현했다. CLI는 offline `verify-input`, explicit
`sweep --confirm-sweep`, structural `verify`, saved-parameter `strict-replay` 네 command만 허용한다. 새 runner는
preregistration commit 이후의 clean descendant와 신규·상속 source hash를 고정하고, v1 marker/failure bytes가
그대로인지 계속 확인한다. V2 marker를 fsync한 뒤 production context를 열며, 수정된 handoff는
`verification.execution_anchors` mapping만 structural verifier에 전달한다. Prediction과 metric 경계 모두
Warning을 fatal로 취급하고, crash/orphan은 같은 v2 retry를 막는다. Local row report와 raw-free aggregate result,
final-only zero-prediction recovery, 별도 saved-parameter strict replay를 유지한다. Synthetic 13개와 전체 unit 530개,
integration 118개(의도된 skip 1개)가 통과했고 production v2 output 세 경로는 모두 absent다. 이 runner commit
단계에서도 checkpoint probability replay·threshold metric·generation·tool·official-test·v1 retry는 0회다.

Clean runner commit에서 `verify-input`을 통과한 뒤 v2 `sweep`을 정확히 한 번 실행했다. 사전등록한 모든 11개
threshold를 winner 선택 없이 보고했다. Threshold `0.0/0.1/0.2/0.3`은 각각 tool call `55/49/32/25`회로
assigned success `55/55`를 유지했다. `0.4`는 tool 22회·success 54/55, frozen `0.5`는 tool 13회·success
48/55, `0.6`은 tool 10회·success 46/55, `0.7..1.0`은 tool 0회·success 40/55였다. 따라서 이 bounded
CountingEnv action set에서는 낮은 threshold의 추가 tool call 다수가 success를 더 높이지 않았고, 특히 0.3은
0.0과 같은 success에 observed selected-action input/output token 합을 `23624/1385`에서 `10715/612`로 줄였다.
이는 사후 threshold 채택이 아니라 전체 grid의 기술적 trade-off 관찰이다.

Threshold 0.5 confusion은 `(TN,FP,FN,TP)=(35,5,7,8)`로 frozen probe decision을 exact 재현했다. Local report
SHA는 `34088ac9…`, tracked raw-free result SHA는 `c362de86…`; semantic SHA는 각각 `ceac98ed…`,
`45faab2e…`다. Structural verify와 별도 stdlib row join·11×overall/difficulty confusion·success·token/time
재계산이 통과했다. One-shot process는 real 6.09초, maximum RSS `642,842,624` bytes였다. Fit/refit/reselection,
새 generation/tool execution, official-test 접근, v1 retry는 0회다. 이 결과는 이미 model selection에 사용된
development validation의 단일 CountingEnv 및 모든 shared tool action이 성공한 bounded pilot에만 해당하며,
실제 배포 wall-clock·dollar cost나 일반적인 threshold 우월성을 증명하지 않는다.

커밋된 raw-free threshold result만 입력으로 삼아 11개 점의 Markdown 표와 두-panel SVG를 결정론적으로 만들었다.
표는 success, tool/direct count, confusion, selected-action token/time proxy를 모두 싣고, SVG는 assigned success와
tool-call count를 서로 다른 panel로 표시한다. 두 artifact 모두 “winner를 선택하거나 추천하지 않는다”는 경계를
포함한다. Source result SHA `c362de86…`를 exact anchor하고 출력이 한 byte라도 달라지면 verify가 실패한다.
Markdown SHA는 `527e5a09…`, SVG SHA는 `5ceb8045…`이며 build/verify에서 새 metric·prediction·model operation·
threshold selection은 0회다.

## 연구 질문

> LLM이 답변을 생성하기 직전의 hidden state에는 외부 도구의 필요성을 구분할 수 있는 신호가 존재하는가?

이번 최초 baseline은 model-selection validation AUROC `0.931069658992`와, 그 뒤 규칙을 바꾸지
않고 한 번 평가한 official-test AUROC `0.918069930256`에서 hidden representation에 local binary
label을 선형적으로 구분하는 신호가 있음을 보여준다. 다만 local label은 객관적인 tool 필요성
ground truth가 아니라, **고정한 모델·prompt·backend·dtype·generation·parser 조건에서 tool 없이
직접 정답을 냈는가**라는 행동 관찰값이다. 따라서 논문의 official performance reproduction이나
실제 tool routing 효과로 해석하지 않는다. Null은 임의로 0/1로 바꾸지 않았고 smoke 12행도
학습·선택·metric에서 제외했다.

## 저장소 구조

```text
.
├── .python-version              # uv가 선택할 CPython patch version
├── uv.lock                     # 정확한 transitive dependency와 artifact hash
├── configs/                     # model·label·probe·평가·observability 계약
├── data/
│   ├── manifests/               # source·선택 ID·hash metadata
│   ├── notices/                 # license 선언과 재배포 경계
│   ├── cache/                   # Hub source cache, Git 제외
│   └── processed/               # 선택된 실제 row, Git 제외
├── experiments/
│   ├── manifests/               # local report SHA·runtime·code evidence, Git 추적
│   └── local/                   # machine별 smoke report, Git 제외
├── environments/
│   ├── probe/                   # 보존된 linear_probe_v1 sklearn/NumPy 2.2.6 환경
│   └── probe_v2/                # NumPy만 2.3.1로 바꾼 별도 v2 환경
├── models/                      # model provenance manifest와 license notice
├── scripts/
│   ├── diagnose_runtime.py      # Python/package/device/tensor 진단 CLI
│   ├── prepare_when2tool_dataset.py
│   ├── prepare_qwen3_model.py   # 고정 model 검증·tokenize·forward CLI
│   ├── generate_qwen3_labels.py # local no-tool label authoring·generation·검증 CLI
│   ├── extract_qwen3_hidden_states.py # current hidden-state 추출·검증 CLI
│   ├── prepare_probe_split.py    # label-blind probe 역할 사전 고정·검증 CLI
│   ├── prepare_probe_materialization.py # 900행 materialization 계약 authoring·검증
│   ├── materialize_probe_dataset.py # preflight, 45-shard 실행, compaction, readiness
│   ├── prepare_probe_training.py # no-fit linear-probe 학습·선택 계약 authoring·검증
│   ├── prepare_probe_training_v2.py # NumPy-only v2 계약 authoring·검증
│   ├── train_probe.py            # 고정 계약 실행·resume·structural/no-fit replay CLI
│   ├── train_probe_v2.py         # NumPy-only v2 preflight·training one-shot runner
│   ├── record_probe_training_failure.py # 보존된 v1 실패 marker의 raw-free evidence
│   ├── record_toolfailbench_routing_pilot_failure.py # Phase 8 v1 materialization 실패 evidence
│   ├── prepare_probe_warning_diagnostic.py # failure-informed diagnostic 계약 authoring·검증
│   ├── run_probe_warning_diagnostic.py # 별도 one-shot first-warning 진단·검증
│   ├── prepare_probe_official_test.py # official-test 접근·평가 계약 authoring·검증
│   ├── prepare_probe_official_test_evaluation_v2.py # v3 readiness→평가 handoff 계약 authoring·검증
│   ├── evaluate_probe_official_test_v2.py # v3 handoff frozen checkpoint 평가·검증·replay CLI
│   ├── materialize_probe_official_test.py # source·preflight·label·feature·readiness runner
│   ├── evaluate_probe_official_test.py # frozen checkpoint의 terminal 평가·replay runner
│   ├── record_official_test_source_failure.py # 보존 marker의 raw-free 실패 evidence
│   ├── prepare_official_test_source_diagnostic.py # source warning diagnostic 계약 authoring·검증
│   ├── run_official_test_source_diagnostic.py # 별도 one-shot source warning 진단·검증
│   ├── prepare_official_test_source_http_preflight.py # regular-HTTP preflight 계약 authoring·검증
│   ├── run_official_test_source_http_preflight.py # 별도 one-shot regular-HTTP preflight runner
│   ├── prepare_official_test_source_index_v2.py # verified blob의 offline row-access 계약 authoring·검증
│   ├── prepare_probe_official_test_materialization_v2.py # source-index v2 기반 Qwen materialization 계약 authoring·검증
│   ├── materialize_probe_official_test_v2.py # fixed v2 preflight·labels·features·readiness runner
│   ├── record_probe_official_test_materialization_failure_v2.py # terminal v2 preflight failure evidence
│   ├── prepare_probe_official_test_materialization_v3.py # ID-domain adapter v3 계약 authoring·검증
│   ├── validate_agent_trace.py # Phase 13 trace validate/local-store/verify CLI
│   └── materialize_probe_official_test_v3.py # fixed v3 adapter·preflight·materialization runner
├── src/
│   └── agent_tool_reliability/
│       ├── agent/               # routing, tool execution, workflow
│       ├── datasets/            # source 검증, strict decode, selection
│       ├── evaluation/          # label protocol, metrics, harness, failure analysis
│       ├── models/              # model loading·generation, hidden state, probe
│       ├── observability/       # resource snapshot과 agent-trace schema/privacy 계약
│       └── utils/
│           └── runtime.py       # MPS/CPU와 dtype 선택 정책
└── tests/
    ├── unit/                    # 작은 단위의 독립 테스트
    ├── integration/             # 여러 컴포넌트를 연결한 테스트
    └── probe/                   # 격리된 sklearn 환경의 synthetic probe 테스트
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

Phase 1-G evidence가 root `uv.lock`을 materialization 실행환경으로 고정하므로 이 파일은 변경하지 않았다. 최초 probe dependency는 `environments/probe/`에 격리했고, 실패 뒤 NumPy fix만 적용하는 v2는 `environments/probe_v2/`에 다시 분리했다.

```bash
uv lock --project environments/probe --check --offline --no-build --python 3.11.15
uv sync --project environments/probe --locked --offline --no-build --python 3.11.15 --check
```

Probe 환경은 macOS arm64, Python 3.11.15, uv 0.11.19, scikit-learn 1.9.0과 그 exact dependency graph를 고정한다. `package=false`와 `no-build=true`로 local package 설치와 source build를 막는다. Cold machine에서는 검증된 wheel을 먼저 cache에 준비해야 offline 실행이 가능하다.

`probe_v2`는 같은 Python·platform·uv·wheel-only 정책과 package graph를 유지하고 NumPy만
`2.2.6`에서 `2.3.1`로 바꾼다.

```bash
uv lock --project environments/probe_v2 --check --offline --no-build --python 3.11.15
uv sync --project environments/probe_v2 --locked --offline --no-build --python 3.11.15 --check
```

이 환경 확인은 실제 `identity(15)` numerical preflight가 아니다. 그 preflight는 v2 계약을
commit한 뒤 별도 durable one-shot 경로에서만 실행한다.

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
HF_HUB_OFFLINE=1 uv run --locked --offline python scripts/extract_qwen3_hidden_states.py tokenize --offline
HF_HUB_OFFLINE=1 uv run --locked --offline python scripts/extract_qwen3_hidden_states.py extract --offline --all-selected --confirm-extraction
HF_HUB_OFFLINE=1 uv run --locked --offline python scripts/extract_qwen3_hidden_states.py verify --offline
HF_HUB_OFFLINE=1 uv run --locked --offline python scripts/prepare_probe_split.py prepare --offline
HF_HUB_OFFLINE=1 uv run --locked --offline python scripts/prepare_probe_split.py verify --offline
HF_HUB_OFFLINE=1 uv run --locked --offline python scripts/prepare_probe_materialization.py verify-protocol --offline
HF_HUB_OFFLINE=1 uv run --locked --offline python scripts/materialize_probe_dataset.py preflight --offline
HF_HUB_OFFLINE=1 uv run --locked --offline python scripts/materialize_probe_dataset.py materialize-labels --offline
HF_HUB_OFFLINE=1 uv run --locked --offline python scripts/materialize_probe_dataset.py materialize-features --offline
HF_HUB_OFFLINE=1 uv run --locked --offline python scripts/materialize_probe_dataset.py readiness --offline
HF_HUB_OFFLINE=1 uv run --locked --offline python scripts/materialize_probe_dataset.py verify --offline
uv run --locked --offline python scripts/prepare_probe_training.py verify-contract --offline
uv run --locked --offline python scripts/prepare_probe_training_v2.py verify-contract --offline
uv run --locked --offline python scripts/prepare_probe_warning_diagnostic.py verify-contract --offline
PYTHONHASHSEED=17 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  uv run --project environments/probe --locked --offline --no-build --python 3.11.15 \
  python scripts/run_probe_warning_diagnostic.py verify-input --offline
PYTHONHASHSEED=17 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  uv run --project environments/probe --locked --offline --no-build --python 3.11.15 \
  python scripts/run_probe_warning_diagnostic.py verify --offline
PYTHONHASHSEED=17 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  uv run --project environments/probe --locked --offline --no-build --python 3.11.15 \
  python -m unittest -v tests.probe.test_probe_training \
    tests.probe.test_probe_training_artifacts tests.probe.test_probe_warning_diagnostic
PYTHONHASHSEED=17 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  uv run --project environments/probe --locked --offline --no-build --python 3.11.15 \
  python scripts/train_probe.py verify-input --offline
PYTHONHASHSEED=17 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  uv run --project environments/probe_v2 --locked --offline --no-build --python 3.11.15 \
  python scripts/train_probe_v2.py verify-input --offline
PYTHONHASHSEED=17 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  uv run --project environments/probe_v2 --locked --offline --no-build --python 3.11.15 \
  python scripts/train_probe_v2.py verify-preflight --offline
PYTHONHASHSEED=17 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  uv run --project environments/probe_v2 --locked --offline --no-build --python 3.11.15 \
  python scripts/train_probe_v2.py verify --offline
PYTHONHASHSEED=17 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  uv run --project environments/probe_v2 --locked --offline --no-build --python 3.11.15 \
  python scripts/train_probe_v2.py strict-replay --offline
uv run --locked --offline python scripts/prepare_probe_official_test.py verify --offline
uv run --locked --offline python scripts/record_official_test_source_failure.py verify --offline
uv run --locked --offline python scripts/run_official_test_source_diagnostic.py verify-input --offline
HF_HUB_DISABLE_XET=1 uv run --locked --offline python scripts/run_official_test_source_http_preflight.py verify --offline
uv run --locked --offline python scripts/prepare_official_test_source_index_v2.py verify --offline
uv run --locked --offline python scripts/index_probe_official_test_source_v2.py verify --offline
uv run --locked --offline python scripts/prepare_probe_official_test_materialization_v2.py verify --offline
uv run --locked --offline python scripts/materialize_probe_official_test_v2.py verify-input --offline
uv run --locked --offline python scripts/record_probe_official_test_materialization_failure_v2.py verify --offline
uv run --locked --offline python scripts/prepare_probe_official_test_materialization_v3.py verify --offline
uv run --locked --offline python scripts/materialize_probe_official_test_v3.py verify-input --offline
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
| Feature 입력 계약 | Tool-visible current prompt 12개, 입력당 338~380 tokens, 총 4,233 tokens, 마지막 boundary token ID 271 |
| Hidden-state smoke | MPS/FP16 base `Qwen3Model`, `[12,29,2048]`을 CPU FP32로 저장, finite/nonzero 12/12 |
| Hidden artifact | payload `2,850,816` bytes, semantic `53c6c541…`, 현재 file SHA `67a52ff1…` |
| Feature evidence | protocol `4af87465…`, report `1cbfdeda…`, tracked evidence `ad9c91d3…` 검증 통과 |
| Probe split source | 고정 train 900행, 15 environments × 3 difficulties × 20, full semantic `5b633a7d…` |
| Probe 역할 | `train=708`, `validation=180`, `development_smoke=12`; assignment `4a5da37b…` |
| Validation environments | `CountingEnv`, `DecodingEnv`, `ListManipulationEnv` 전체 행 |
| Probe readiness | Label·feature exact 900행 join, feature rows valid, primary split 양 class 존재; computed `probe_training_allowed=true` |
| 900행 materialization plan | 15 environments × 3 difficulties = 45 shards, shard당 20행, plan `e5d1da11…` |
| Full label 입력 계약 | 900개, 267~1,958 tokens, 총 441,570, aggregate `c20de5c2…` |
| Full feature 입력 계약 | 900개, 230~1,921 tokens, 총 408,214, aggregate `79b6f9ee…` |
| Full-run preflight | 고정 stress row 15개 실제 MPS 실행 성공; 0=4, 1=7, null=4, tool execution=0 |
| Preflight feature | `[15,29,2048]`, CPU FP32 Safetensors, finite/nonzero 15/15 |
| Preflight 시간·메모리 | 첫 실행 354.02초, process maximum RSS `8,760,311,808` bytes; strict-resume 재검증 5.79초 |
| Preflight evidence | label `571dccfc…`, feature tensor `3cece06a…`, feature report `a5da9295…`, tracked evidence `a81fd429…` |
| Full behavioral labels | 900행: 0=292, 1=487, null=121; exact 45/45 shard |
| Label split coverage | train 215/387/106, validation 73/94/13, smoke 4/6/2 (`0/1/null`) |
| Label execution | runner elapsed 11,201.90초, process real 11,234.41초, maximum RSS `11,305,254,912` bytes |
| Label evidence | records `cef3e4e7…`, tracked evidence `c83cea97…`; strict-resume 45/45 skip |
| Full hidden features | 900행 × 29 layers × 2,048 dimensions, CPU FP32, finite/nonzero 900/900; exact 45/45 shard |
| Feature payload | hidden values `213,811,200` bytes; input 230~1,921 tokens, 총 408,214 |
| Feature execution | runner elapsed 531.69초, process real 537.32초, maximum RSS `11,008,049,152` bytes |
| Feature evidence | records `7f3c4e4e…`, tracked evidence `65e51605…`; strict-resume 45/45 skip |
| Consolidated feature | `[900,29,2048]` FP32, payload SHA `e10de3a4…`, file SHA `e8ee4719…`, metadata 없음 |
| Readiness coverage | train 602/708 binary-valid(85.03%), validation 167/180(92.78%); null 121개 보존 |
| Readiness evidence | report semantic `c914bd84…`, tracked evidence `6087f830…`; strict resume·full verify 통과 |
| Probe training input | Fit train 602(0=215, 1=387), selection validation 167(0=73, 1=94); null 121·smoke 12 제외 |
| Probe representation | `[29,2048]` C-order flatten → 59,392 FP64 features; train-only StandardScaler 1회 |
| Probe candidate contract | sklearn 1.9.0 L2/lbfgs, `C={1,0.1,0.01,0.001,0.0001,0.00001}`, `tol=1e-6`, `max_iter=5000`; warning·미수렴 시 전체 실패 |
| Probe selection contract | Validation logit AUROC q12 최대 → log loss q12 최소 → 더 작은 C; threshold `p1>=0.5` |
| Probe contract evidence | Contract `406bdf05…`; fit·prediction·metric·refit·official test 접근 0회 |
| Probe runner preflight | 고정 contract·5개 input bytes·구현·lock·runtime 재검증; 900/train602/validation167, fit·prediction·metric 0회 |
| Probe persistence boundary | 첫 fit 전 durable marker, 8-tensor metadata-free checkpoint, directory 단위 atomic publish, 실패 후 auto-retry 금지 |
| Probe replay boundary | structural verify와 saved scaler·6 candidate parameter 기반 no-fit metric/selection replay 분리 |
| Probe synthetic tests | 격리 환경 core/artifact 29개 + CLI integration 8개 통과 |
| Probe v1 최초 production attempt | 1회; scaler 단계 통과 뒤 `C=1.0` candidate 0 fit/prediction 구간의 fatal `RuntimeWarning`으로 fail-closed, real 2.65초, maximum RSS `1,364,819,968` bytes |
| Probe v1 failure marker | `attempt.v1.json` 3,874 bytes, file SHA `31c415b8…`, semantic `ffedde22…`; `automatic_retry_after_marker=false` |
| Probe v1 failure evidence | Raw-free tracked file 6,229 bytes, file SHA `ef92768a…`, semantic `65203ae7…`; marker/current hash·부재 산출물·retrospective process 관찰을 구분해 검증 |
| Probe v1 미생성 산출물 | Candidate checkpoint/report, final bundle, tracked **success** evidence 모두 없음; candidate 1~5·metric·winner·official test 접근 없음 |
| 실패 후 conditioning 진단 | 별도 사전등록 없이 train hidden의 pure NumPy 요약을 1회 계산함(모델/scaler API fit·prediction·metric 없음): raw -311~1,452, zero-variance 2,048 features, standardized max-abs 10.237; warning 원인을 증명하지 않으며 향후 protocol은 이 관찰을 이미 봤다고 명시해야 함 |
| Pre-contract synthetic warning | NumPy 2.2.6 `identity(15) @ identity(15)` 1회에서 divide-by-zero/overflow/invalid `RuntimeWarning`; 결과는 exact identity, max error 0.0 |
| Warning diagnostic contract | 별도 namespace, 14개 fixed operation, first-warning-stop/no-retry, contract SHA `021dba2c…`; 사전등록 시 numerical diagnostic attempt 0회 |
| Warning diagnostic runner | 고정 입력·runtime·v1 실패 상태를 재검증하고 첫 warning의 bounded metadata만 report/evidence로 남기는 one-shot transaction; runner commit 시 numerical attempt 0회 |
| Warning diagnostic result | 정확히 1회 실행; `classifier_fit`, `divide by zero encountered in matmul`, scikit-learn `_linear_loss.py:219`; report `1265faf0…`, evidence `9c64f01e…`; 후속 numeric/metric/selection/test 0회 |
| Probe v2 preregistration | 별도 환경·config·namespace에 NumPy `2.2.6 → 2.3.1`만 변경; contract `dd45f848…`, v2 lock `03de3dce…`; 사전등록 시 v2 preflight·fit·prediction·metric·selection·official test 접근 0회 |
| Probe v2 runner | Fixed 6-command CLI, prereg Git ancestry·clean gate, durable one-shot preflight/training marker, raw-free exact report/evidence, structural verify와 no-fit strict replay 분리; synthetic runner 52개 + CLI 7개 통과, runner commit 시 production numerical path 0회 |
| Probe v2 one-shot preflight | NumPy 2.3.1 `identity(15) @ identity(15)` 정확히 1회; warning 0, shape `[15,15]`, FP64, finite, exact identity 모두 통과; outcome `preflight-passed` |
| Probe v2 preflight evidence | Local report 6,616 bytes, SHA `c7c1c259…`, semantic `f1a9de42…`; tracked evidence 6,951 bytes, SHA `4df8989f…`, semantic `a459dc6b…`; strict verify 통과 |
| Probe v2 preflight boundary | 전체 process real 7.72초, maximum RSS `133,414,912` bytes; production data·fit·prediction·metric·selection·refit·official test 0회 |
| Probe v2 one-shot production | 정확히 1회; train-only scaler + fixed C 6개 모두 warning 없이 수렴, selected candidate 4 / `C=0.0001`; refit·threshold sweep·official test 없음 |
| Probe v2 selected validation | Binary-valid 167행; AUROC q12 `0.931069658992`, log loss q12 `0.415378056377`, accuracy `0.8562874251`, balanced accuracy `0.8585689303`, confusion `64/9/15/79` |
| Probe v2 training evidence | Checkpoint 4,276,968 bytes SHA `9b596fbd…`; report 164,151 bytes SHA `a15109cb…`; tracked evidence 9,682 bytes SHA `0a39dab6…`; structural verify와 no-fit strict replay 통과 |
| Probe v2 production runtime | 전체 process real 63.01초, maximum RSS `1,512,325,120` bytes; strict replay real 6.18초, fit 0회 |
| Official-test preregistration | Frozen train-only candidate 4 / `C=0.0001`, no refit, threshold `0.5`, overall logit AUROC primary, null 보존, 3개 subgroup, one source campaign·one terminal metric attempt; contract SHA `074a5d6b…` |
| Official-test source attempt | `index-source` 정확히 1회; online metadata 뒤 `hf_hub_download` 구간 fatal `DeprecationWarning`, exit 2; 0-byte incomplete, row parser·index·success manifest 미도달 |
| Official-test source failure evidence | Marker `4b9062de…`, raw-free tracked evidence `3aaf9068…`; 동일 v1 재실행·preflight 금지, 정확한 warning message/origin과 root cause 미확정 |
| Source-download diagnostic preregistration | 별도 cache·marker·result namespace, first-warning terminal capture, no-warning이면 LFS SHA/size만 검증; 계약 단계 network·download·row read·preflight·metric 0회 |
| Official-test v3 materialization | 실제 2,250행, 0=742 / 1=1,217 / null=291, binary coverage 87.07%, feature `[2250,29,2048]` finite/nonzero |
| Official-test terminal evaluation | Candidate 4 / `C=0.0001`, AUROC q12 `0.918069930256`, log loss q12 `0.362271081189`, accuracy `0.8422664625`, balanced accuracy `0.8309671832`, confusion `582/160/149/1068` |
| Official-test evaluation evidence | Result SHA `3da18ac5…`, predictions SHA `81c47d5d…`, tracked evidence SHA `b8f7e5ef…`; saved-parameter strict replay와 독립 metric 재계산 일치 |
| Official-test evaluation runtime | One-shot real 6.38초, maximum RSS `5,266,358,272` bytes; fit/refit/reselection/threshold search 0회 |
| Native validation baseline | Common evaluable 157행 balanced accuracy `0.5068493151`, accuracy `0.5414012739`, confusion `1/72/0/84`; tool execution 0회 |
| Probe-vs-native paired result | Common 157행 probe/native balanced accuracy `0.8550228311 / 0.5068493151`, difference `+0.3481735160`; probe-only correct 63, native-only correct 14, exact McNemar `p=1.4140724088e-08` |
| Paired comparison evidence | Local report SHA `b7c670e0…`, tracked raw-free evidence SHA `8df5d765…`; fit/refit/native regeneration/tool execution/official-test access 0회 |
| Prompt-router validation baseline | Exact decision 120/180, common evaluable 111행 balanced accuracy `0.6331449468`, accuracy `0.6486486486`, confusion `25/22/17/47`; tool execution 0회 |
| Prompt-router evidence | Local report SHA `fdd72556…`, tracked raw-free evidence SHA `ed2bc888…`; prompt 후보 탐색·task-success 채점·official-test access 0회 |
| Three-router comparison contract | Same-row binary common population, `probe-prompt`·`prompt-native` BA differences primary, null availability 4 slices; contract SHA `66fb5f29…`, paired join·metric 0회 |
| Three-router comparison runner | Fixed 4-command CLI, marker-before-join, source-free structural verify와 source-based strict replay, no-retry/no-clobber/raw-free persistence |
| Three-router same-row result | Common 103행 BA probe/prompt/native `0.8609422492 / 0.6766717325 / 0.5106382979`; primary differences `+0.1842705167 / +0.1660334347` |
| Three-router comparison evidence | Local report SHA `07d31a9c…`, tracked raw-free evidence SHA `6b3faa4c…`; fit·prediction 재계산·regeneration·tool/test access 0회 |
| Phase 2 report | `experiments/baseline/result.v1.json` SHA `a4bc47eb…`, `summary.md` SHA `02a77040…`; 독립 분모와 same-row 분모 분리, tool/task-success 한계 명시 |
| Counting routing pilot contract | Validation CountingEnv binary-valid 55행, shared action generation, bounded 3-tool executor, assigned-success 분모 55; contract SHA `b8d0086f…`, generation/tool/metric 0회 |
| Counting routing pilot runner | Fixed 4-command CLI, marker-before-generation/tool, 3-tool bounded executor, crash/orphan no-retry, source/metric strict replay와 raw-free aggregate evidence; production generation/tool/metric 0회 |
| Counting routing pilot result | Shared action 55/55 parse·execute·correct; assigned success native/probe/prompt `1.0 / 0.8727272727 / 0.5454545455`; report `5bfd35d5…`, evidence `c5173bda…` |
| Phase 2 aggregate v2 | Decision common 103행과 Counting success 55행을 분리한 raw-free versioned report; result `088ec4c6…`, semantic `f2ffb2d5…`, summary `e45ca1a4…` |
| Counting threshold contract | Fixed `0.0..1.0` step 0.1, saved candidate 4 no-fit replay, all points/no winner, success·tool count·token/time proxy; contract `0ca39f80…` |
| Counting threshold runner | Fixed 4-command probe_v2 CLI, marker-before-checkpoint/feature read, structural verify, no-fit strict replay, final-only aggregate recovery |
| Counting threshold v1 attempt | Marker 뒤 structural-verifier argument TypeError로 terminal fail-closed; prediction replay·threshold metric 0회, same-v1 retry 금지; failure evidence semantic `d88150f7…` |
| Counting threshold v2 contract | V1 policy digest exact `352bd702…`, sole behavior fix `context.execution_anchors`, disjoint outputs, preserved v1 failure; contract `9c976b7f…` / semantic `9dc0a847…` |
| Counting threshold v2 runner | Fixed 4-command CLI, corrected structural anchor handoff, marker-before-numeric, warning-fatal/no-retry, raw-free aggregate and no-fit replay; production metric 0회 |
| Counting threshold v2 result | Success/tool calls: t=0.0 `55/55`, t=0.3 `55/25`, t=0.4 `54/22`, t=0.5 `48/13`, t=0.7 `40/0`; all 11 points/no winner; result `c362de86…` |
| Counting threshold report | Deterministic all-point Markdown `527e5a09…` + two-panel SVG `5ceb8045…`; source exact `c362de86…`, no selection/recompute |
| ToolFailBench routing materialization v1 | 40행 generation·feature 완료 뒤 runtime validator key/device 오타로 게시 전 fail-closed; candidate 보존, metric/tool/fit 0회, same-v1 retry 금지 |
| ToolFailBench materialization recovery v2 | Preserved report/tensor corrected full verify PASS; source bytes 불변, report `618ba75f…`, evidence `2c719b7f…`; numerical reexecution·metric 0회 |
| ToolFailBench recovered routing pilot | 40행 overall route accuracy default/probe/prompt `0.650 / 0.875 / 0.725`; no-fit strict replay PASS, report `4cb1553a…`, evidence `bbf1610c…`; descriptive routing-only, no winner/tool/final-answer evaluation |
| ToolFailBench risk-aware holdout materialization | 20/20 shard, 959/959행 generation·feature 완료; manifest `4c7a9c69…`, evaluation 전 fit/refit·metric 0회 |
| ToolFailBench risk-aware holdout result | Accuracy default/prompt/probe/risk-aware `0.6184 / 0.6382 / 0.8884 / 0.8123`; 4:1 cost `1.0553 / 1.3785 / 0.2993 / 0.6820`; risk-aware가 frozen probe보다 나쁜 부정적 결과, strict replay PASS |
| ToolFailBench risk-aware report | Committed evidence-only Markdown SHA `d1a2f338…`; overall/domain/failure-mode/same-row/band와 미채택 결론, 새 metric·prediction·selection 0회 |
| BFCL failure-aware materialization | 9/9 shard, 479/479 prompt generation·feature 완료; prompt parse direct/tool/null `209/257/13`, feature finite/nonzero `479/479`, manifest `1dde2e79…`; performance metric·fit/refit 0회 |
| BFCL failure-aware result | Accuracy probe/prompt/risk-aware `0.5491 / 0.8476 / 0.7161`; 4:1 cost `0.6388 / 0.3278 / 0.3403`; risk-aware가 probe보다 개선됐지만 prompt보다 나쁨, strict replay PASS |
| BFCL failure-aware report | Committed evidence-only Markdown SHA `00d138ff…`; overall/category/routing-label/same-row/band와 no-retuning 경계, 새 metric·prediction·selection 0회 |
| ToolFailBench failure analysis | 180 error 중 uncertainty branch 171; probe-only/risk-only correct `121/48`; raw-free 24 categorical cases, tracked analysis SHA `94dc8ce8…` |
| Unified evaluation catalog | 9개 committed result의 provenance·population·scientific role·metric을 표준화; JSON `7c971d97…`, Markdown `37e6c360…`; cross-population ranking/metric recomputation 없음 |
| Unified evaluation catalog v2 | Immutable v1 + BFCL = 10개 source; JSON `231720bc…`, Markdown `91cd89a7…`; aggregate 검산만 수행하고 새 metric·ranking·selection 없음 |
| Cross-benchmark divergence verify failure | Production build 1회 뒤 최초 verify가 source mapping key-order/tuple-order 비교에서 fail-closed; result bytes 보존, evidence `a922fd19…`, metric 해석·결과 수용 0회 |
| Divergence verifier correction v2 contract | Mapping order만 비의미화하고 exact key/hash·Git provenance·기존 산술/renderer/result bytes를 고정; contract `520c001a…`, corrected replay 0회 |
| Divergence corrected verifier v2 runner | Fixed 4-command CLI, marker-before-replay, order-insensitive exact mapping key/hash, crash/no-retry, evidence-only recovery와 raw-free evidence; production corrected replay 0회 |
| Cross-benchmark divergence verified result | Corrected replay·structural verify·strict replay PASS; ToolFailBench risk-aware−probe accuracy/cost `-0.0761 / +0.3827`, BFCL `+0.1670 / -0.2985`; result `8405053f…`, report `20c71000…`, evidence `780967fa…`, pooled effect·winner 없음 |
| Phase 12 single-layer ablation | Corrected recovery·structural verify·no-fit strict replay PASS; validation AUROC middle-14 `0.892888370737` (vs all-layer `-0.038181288254`), last-28 `0.811570970563` (`-0.119498688429`); evidence `279cecb6…`, validation-only/no winner |
| Phase 13 agent-trace contract | Roadmap 12 fields + `schema_version`, route invariants, strict JSON, recursive credential-key scan, local-only per-trace/no tracked row; runtime trace write·model/tool/metric 0회 |
| Phase 13 agent-trace runtime | Standard-library validator + `0700` root/`0600` file, fsync·hard-link no-clobber·partial candidate retry block; synthetic 28/28, production trace/agent/tool/metric 0회 |
| Phase 13 trace-adapter contract | Exact 15-field event→13-field trace mapping, monotonic-ns latency·token sum, no clock/UUID/persistence/workflow import, separate production run contract required; implementation·runtime 0회 |
| Phase 13 trace-adapter runtime | Standard-library deterministic mapper, base validator delegation, nested output isolation; synthetic direct/tool/abstain + private-store integration 17/17, production workflow/trace 0회 |
| Phase 13 integration-smoke contract | Synthetic direct/tool/abstain 3경로, bounded pure tool, exact graph nodes, marker-before-operation/no-retry, raw-free evidence; runner/workflow/tool/trace 0회 |
| Integration-smoke environment correction v2 | V1 root `langgraph` import failure 보존; behavior 불변, isolated workflow Python 3.11.15/LangGraph 1.2.9/lock와 `tests/workflow`만 추가 고정; production operation 0회 |
| Integration-smoke v2 runner | Exact 3-path LangGraph, pure tool, adapter/private store, marker/no-retry, raw-free evidence/strict replay; isolated synthetic `14/14`, production state `start` |
| Integration-smoke verified result | One-shot exact direct/tool/fallback paths `1/2/1`, trace 3개 private store, structural verify + strict replay PASS; evidence `bd0abd20…`, performance claim 없음 |
| Calculator live multi-step contract | Fixed preflight IDs 3, frozen Phase7 probability/input-token tensors, threshold 0.5, safe AST live tool, assigned 3 tasks/9 steps, direct terminal skip; value read·tool·metric 0회 |
| Calculator live multi-step runner | Sequential LangGraph + safe AST + attempted-step private trace + fixed-denominator metrics/no-retry; isolated synthetic `12/12`, production state `start` |
| Calculator live multi-step result | One-shot task success `0/3`, completed steps `2/9`, actual tool correctness `2/2`; all tasks terminal tool-skip, trace 5, structural + strict replay PASS; evidence `4ae1ffbb…` |
| Oracle final-answer contract | Same Calculator 3 tasks, all-tool diagnostic control, Qwen greedy 32 tokens, strict tag parser와 4 failure categories; runtime operation 0회, deployable policy 아님 |
| Oracle final-answer runner | Actual bounded tool chain + Qwen lazy generation + strict parser/private trace transaction; synthetic `10/10`, production state `start` |
| Oracle final-answer V1 failure | Generation 완료 뒤 tokenizers fork warning 4회로 warning-fatal fail-closed; result 해석·채택 0회, same V1 retry 금지 |
| Oracle final-answer V2 result | Warning-free Oracle tools 9 + Qwen generation 3; exact `0/3`, format failure `3/3`, Result-Ignore/Fabrication 0; structural + no-generation strict replay PASS |
| Phase 14 Docker portable | 최초 context ≥`3.86 GB` 실패 보존 뒤 whitelist correction; corrected `8.58 MB`, build/runtime network-none portable 각 `164/164` PASS; image `sha256:04d8d91d…`, hosted CI 미측정 |
| Runtime observability | RSS·virtual size·current-process peak RSS·physical memory를 byte 단위로 분리; 현재 예시 RSS `20,332,544` vs VSZ `445,776,068,608`, 과거 99GB 원인 미확정 |
| Portable CI | Clean-checkout explicit 41 modules / 265 tests; GitHub Actions configured, local ignored artifact-dependent full suite와 구분 |
| Tests | Root unit 978개(skip 2) + integration 235개(skip 3); workflow runtime tests는 isolated lock에서 별도 실행; portfolio facts/links 4개 포함 |

Phase 1-A의 tensor smoke는 작은 tensor의 allocation과 덧셈만 확인했다. Phase 1-C에서는 Qwen3-1.7B의 짧은 입력 1개에 대한 전체 model forward를 확인했고, Phase 1-D에서는 최대 1,024 new tokens의 실제 generation을 확인했다. Phase 1-E에서는 task마다 full-sequence hidden tuple을 계산한 뒤 마지막 input-token vector만 CPU로 옮겨 보존하고 나머지는 즉시 해제했다. 그래도 긴 context 전반·모든 operator 조합·probe 학습·성능을 검증한 결과는 아니다. Model tensor footprint `3,441,150,208` bytes는 parameter와 buffer 크기이지 MPS peak memory나 benchmark가 아니다.

공식 fixed code의 label path는 vLLM/BF16, tensor parallel 4, 최대 12 rounds와 round당 2,048 tokens를 사용한다. `hard_no_tool` 요청은 실제로 `no_tool` user policy가 되며 tool schema는 계속 보이고, tool call은 실행 전에 거부된다. 공개 runner는 model revision과 generation seed를 고정하지 않고 model의 sampling 설정을 상속한다. 또한 기본 no-reasoning detector와 관대한 parser/scorer를 사용한다. 이번 local protocol은 Transformers/MPS FP16, greedy, reasoning을 허용하는 독립 작성 prompt·schema·strict parser를 사용하므로 official reproduction이라고 부르지 않는다. Hard task `13001`은 1,024-token 상한에 도달했으며, 이 실패를 숨기거나 `label 1`로 바꾸지 않았다.

Tracked evidence manifest는 생성과 같은 process에서 report bytes, model·dataset·protocol, 실행에 관여한 project source, `uv.lock`, Python/package/MPS 정보를 함께 hash로 고정한다. Offline verify는 이 digest와 report의 schema·state 전이를 다시 검사한다. 다만 raw output을 보존하지 않으므로 숫자 정답을 다시 parse·채점하거나 2번째 round의 prompt lineage를 재생하지는 못한다. 또한 length-limit은 내용을 parse하기 전에 종료 판정하므로 “strict-valid tool-call round 0”이 그 잘린 출력 안에 tool marker도 전혀 없었다는 뜻은 아니다. 즉 “구조 검증 + 생성 시점 digest anchor”이지 raw trace 재현은 아니다.

Phase 1-E의 fixed reference extractor는 HF/BF16과 automatic device placement에서 full causal-LM forward를 수행하고 마지막 input position의 hidden tuple을 CPU FP32로 저장한다. Local adaptation은 macOS MPS 제약과 불필요한 LM head 계산·full-vocabulary logits materialization을 피하기 위해 FP16/manual placement/eager attention과 내부 base `Qwen3Model` forward를 사용한다. Causal-LM wrapper와 tied output weight 자체는 load된다. Full-sequence hidden tuple은 task별 forward 중 materialize되지만 Git에 저장하지 않으며, 마지막 token의 `[29,2048]`만 남긴다. Empty Safetensors metadata와 네 tensor의 dtype·shape·ID·layer order를 강제하고, semantic hash는 hidden뿐 아니라 task ID·token count·layer index bytes도 묶는다. Full extraction 시작 전에 contract/source/`uv.lock` hash를 캡처하고 종료 시 변경 여부를 검사한다.

Feature artifact, local report, tracked evidence는 같은 process에서 **각각** candidate 검증 후 atomic replace한다. 세 파일 전체가 하나의 filesystem transaction인 것은 아니며, 중간 실패가 나면 다음 strict verify가 digest 불일치를 감지해 성공으로 취급하지 않는다. Offline verify는 저장된 tensor bytes를 다시 읽어 hash·schema·finiteness·정렬을 확인하지만 model forward를 재실행해 activation 값을 재계산하지는 않는다. MPS FP16 activation hash가 다른 machine에서도 같다고 주장하지 않는다.

Phase 1-F의 **역할 결정식**은 model label, hidden state, 정답 값을 기준으로 사용하지 않는다. 다만 고정 source가 바뀌지 않았는지 확인하는 full-row integrity hash에는 answer를 포함한 원본 row 전체가 들어간다. Category 안에서 고정 salt·dataset revision·environment 이름을 SHA-256으로 순위화하고 같은 순위의 environment 세 개를 하나의 fold로 묶은 뒤 fold 0을 validation으로 선택했다. 12개 smoke ID는 이보다 먼저 `development_smoke`로 분리한다. Tracked manifest에는 정책·count·ID hash만 두고, 900개 ID와 row semantic hash가 들어 있는 상세 index는 `data/processed/`에 두어 Git에서 제외한다. Official test 2,250행은 dataset card와 논문이 보고한 수일 뿐 이 단계에서 row bytes를 다운로드하거나 읽지 않았다.

`official_as_coded`와 우리 `project_independent_validation_v1`은 서로 다른 실험 namespace다. 공개 코드는 별도 validation 없이 train 900개로 sklearn probe를 학습하고, 성공적으로 생성·채점된 row에서 no-tool direct answer가 맞으면 0, 틀리면 1로 만드는 binary label을 사용하므로 `null` label type이 없다. Output이 아예 없거나 backend가 실패한 경우는 유효한 label row로 간주하지 않는다. 우리 경로는 length limit처럼 판정 불가능한 terminal outcome을 `null`로 보존하고 binary fit/metric에서 제외하되 원래 split을 바꾸거나 다른 행으로 채우지 않는다. Backend·generation process error는 label이 아니라 실행 실패다. Validation 180행은 layer·regularization·threshold 같은 선택에 쓰일 수 있으므로 편향 없는 OOD 최종평가가 아니다. Test를 열기 전에는 refit, seed, null coverage, temperature, threshold와 단 한 번의 test 접근 절차를 별도 protocol로 먼저 고정해야 한다.

Dataset card는 `license: mit`를 선언하지만 고정 tree에는 standalone `LICENSE`와 완전한 copyright notice가 없다. 따라서 실제 upstream row는 계속 Git에서 제외하며, 재배포가 필요해지면 license notice를 다시 확인한다. Fixed reference code snapshot에서도 확인 가능한 `LICENSE`/`NOTICE`를 찾지 못했으므로 upstream prompt·parser·tool schema·source를 복사하지 않고 behavioral specification으로만 관찰했다. Model repository는 고정 revision의 완전한 Apache-2.0 `LICENSE`를 별도로 검증했지만, model file도 local cache에만 둔다. Dataset Viewer나 mutable `main`은 탐색용으로만 사용하고, 재현 경로는 full SHA와 local byte hash를 검증한다.

## 결과에 관한 주의

900개 local behavioral label과 hidden-state feature, computed readiness, 사전등록한 학습 계약과
`linear_probe_v2`, 그리고 한 번의 v3-handoff official-test 평가는 이 독립 protocol에서 hidden
representation의 선형 분리 신호를 확인한 결과다. 그러나 논문의 official accuracy, tool-call
감소율, latency 또는 비용을 재현한 결과는 아니다. 특히 `label 1`은 이 protocol에서 direct answer가
틀렸다는 뜻이지, tool을 실행하면 반드시 맞는다는 뜻이 아니다. Selected validation AUROC
`0.931069658992`는 C 선택에 사용됐지만 official-test AUROC `0.918069930256`는 그 뒤 model·threshold를
바꾸지 않고 한 번 계산했다. Category AUROC는 computational-scale `0.9448`, execution-reliability
`0.8670`, knowledge-boundaries `0.9357`로 차이가 있으며 environment별로도 Decoding `0.3854`부터
Matrix `0.9906`까지 넓다. Aggregate가 좋은 값을 보였다는 이유로 이 차이를 숨기거나 threshold·C를
사후 조정하지 않는다. 별도 diagnostic 1회로 warning의 proximate operation·message·source는
확인했지만 저수준 root cause는 확정하지 않았고, 실패한 v1 또는 diagnostic을 재실행하지 않는다.
