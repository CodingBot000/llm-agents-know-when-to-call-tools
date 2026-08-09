# Probe Configs

`qwen3_1_7b_single_hop900_linear_probe.v1.json`은 최초의
`project_independent_validation_v1` linear-probe baseline을 실행하기 전에 다음을
고정한다.

- Phase 1-G readiness evidence와 exact compact artifact hashes
- Binary-valid train 602행, model-selection validation 167행
- Null 121행과 development smoke 12행 제외
- 29×2,048 hidden feature의 C-order 59,392차원 flatten
- Train-only FP64 `StandardScaler` 1회와 double scaling 금지
- scikit-learn 1.9.0 L2 `LogisticRegression(lbfgs)` candidate 6개
- Warning·미수렴·non-finite candidate가 하나라도 있으면 전체 실행 실패
- Validation AUROC, log loss, 더 작은 C 순서의 사전 고정 selection
- Threshold `0.5`, one-class/zero-denominator metric의 `null` 처리
- 선택된 train-only candidate 보존과 post-selection refit 금지
- Official test 접근·threshold sweep·논문 수치 맞춤 금지

이 config는 label 분포와 materialization 결과를 이미 확인한 뒤 작성했다. 따라서
label-blind 사전등록은 아니지만, probe fit·prediction·metric을 한 번도 계산하기 전의
performance-blind 사전등록이다. Config authoring과 verify는 실제 모델을 학습하지 않는다.

`qwen3_1_7b_single_hop900_linear_probe.v2.json`은 v1의 one-shot runtime 실패와 별도
warning diagnostic 결과를 확인한 뒤 만드는 failure-informed `linear_probe_v2` 계약이다.
Validation metric은 아직 보지 않았으므로 validation-metric-blind이지만 hypothesis-blind는
아니다.

v2의 scientific/runtime 변수 변경은 NumPy `2.2.6 → 2.3.1` 하나뿐이다. 별도
`environments/probe_v2/`와 `project_independent_validation_v2` namespace를 사용하고 다음 v1
규칙은 그대로 유지한다.

- Train 602행과 model-selection validation 167행, null·development smoke 제외
- 29×2,048 C-order FP64 flatten과 train-only `StandardScaler` 1회
- scikit-learn 1.9.0, SciPy 1.17.1, L2/lbfgs, 동일한 여섯 `C`와 fresh estimator
- Validation AUROC, log loss, 더 작은 C 순서의 selection과 threshold `0.5`
- Any-warning·미수렴·non-finite 전체 실패
- Train+validation refit, threshold sweep, official test 접근 금지
- Attempt limit 1, output no-clobber, 실패·crash 뒤 자동 재시도 금지

계약 commit 뒤 production training보다 먼저, v2 NumPy 환경에서 정확히 한 번 수행할 durable
preflight도 고정한다. `identity(15) @ identity(15)`가 warning을 하나도 내지 않고 exact
identity를 반환해야만 v2 training을 한 번 시작할 수 있다. 기존 v1/H-D artifact와 계약은
수정하지 않는다.

이번 config authoring·verify 단계에서는 실제 v2 numerical preflight, production fit,
prediction, project metric, selection, refit, official test 접근을 실행하지 않는다.

`qwen3_1_7b_single_hop_official_test_evaluation.v1.json`은 위 v2 baseline 결과를 본 뒤,
official test row와 metric을 보기 전에 첫 local final-evaluation 규칙을 고정한다. 이 계약은
validation 결과를 이미 본 **validation-informed, official-test-performance-blind** 사전등록이다.

- Selected train-only candidate 4, `C=0.0001`, train 602행 scaler를 그대로 사용
- Train+validation refit, scaler refit, calibration, threshold search 금지
- Positive class 1, threshold `p1>=0.5`; equality는 class 1
- Primary metric은 binary-valid 전체 test logit AUROC
- Log loss, threshold 지표, prevalence, majority baseline, coverage와 null count를 함께 보고
- Category, environment, difficulty subgroup은 descriptive-only
- One-class AUROC와 zero denominator는 `null`과 고정 reason으로 보존
- Test null을 0/1로 대체·backfill·재배정하지 않음
- 한 번의 versioned source-materialization campaign과 한 번의 terminal metric attempt
- Raw row·per-row label/feature/prediction은 local-only, tracked evidence는 aggregate raw-free

Dataset card가 보고한 test 2,250행은 아직 local row bytes로 확인하지 않았다. Contract author와
verify는 standard library만 사용하며 test download/read, fit, prediction, metric, network를
실행하지 않는다. 이 contract의 후속 clean descendant에서 fixed-path runner를 구현하고 tiny
synthetic fixture로 state machine·schema·no-clobber·strict replay를 검증했다. 첫 `index-source`
attempt는 online metadata 뒤 shard acquisition 구간의 fatal `DeprecationWarning`으로 fail-closed됐다.
Row parser·source index·metric에는 도달하지 않았고 동일 v1 재실행은 금지된다. 현재 동결한
diagnostic의 별도 runner commit과 one-shot 결과 전에는 preflight도 허용되지 않는다.

`qwen3_1_7b_single_hop_official_test_source_download_diagnostic.v1.json`은 첫 source
campaign을 재실행하지 않고 `hf_hub_download` 구간의 잃어버린 warning message와 display
origin을 별도 namespace에서 최대 한 번 관찰하기 위한 failure-informed 계약이다.

- 기존 v1 marker·failure evidence·0-byte incomplete cache를 immutable predecessor로 고정
- 별도 ignored Hub cache와 별도 candidate/final/evidence path 사용
- Contract commit 뒤 clean descendant runner commit에서만 network diagnostic 허용
- Durable marker를 `dataset_info`보다 먼저 fsync하고 crash/orphan 뒤 재시도 금지
- 고정 metadata lookup 1회와 고정 shard download 1회 외 network call 금지
- 첫 warning에서 exact category/message/display origin/sanitized stack을 기록하고 즉시 종료
- Warning이 없으면 remote LFS SHA/size와 downloaded file SHA/size만 비교
- Parquet loader import, row parser, row schema/value read, source index, preflight 금지
- Dependency 변경·warning suppression·동일 v1 source retry 금지
- 별도 diagnostic warning과 원 v1 warning의 동일 identity·cause 확정 금지

Contract author·verify는 standard library만 사용하며 Hugging Face Hub import, network,
subprocess, row read, fit·prediction·metric을 실행하지 않는다. Diagnostic 결과에 따른 fix는 이
계약에 포함하지 않으며, 결과를 본 뒤 별도 versioned 계약으로만 고정할 수 있다.

후속 clean descendant에는 이 계약을 그대로 소비하는 fixed-path runner를 구현했다. Runner의
세 command는 offline `verify-input`, 명시적 확인이 필요한 단 한 번의 online `run`, offline
`verify`로 고정되며, synthetic fixture로 marker 선행·첫 warning terminal·crash/orphan
no-retry·exclusive publish·evidence-only recovery를 검증한다. Runner 구현 단계에서는 실제
Hub metadata/download와 official-test row 접근을 수행하지 않는다.

이후 별도 diagnostic을 정확히 한 번 실행한 결과, metadata validation 뒤 `shard_download`에서
`hf_xet.download_files() is deprecated`라는 `builtins.DeprecationWarning`이 terminal stop했다.
현재 runtime의 `huggingface-hub==0.36.2`가 `hf-xet==1.6.0` Xet 경로를 호출한 지점은 확인했지만,
원 v1 warning과 exact identity·low-level cause가 같다고 확정하지 않으며 같은 diagnostic version을
재실행하지 않는다. Row parser·source index·preflight·performance에는 도달하지 않았다.

`qwen3_1_7b_single_hop_official_test_source_http_preflight.v2.json`은 위 terminal
diagnostic 결과를 확인한 뒤, 새 source campaign이나 row 접근보다 먼저 regular-HTTP transport
가설만 검사하도록 사전등록한 별도 계약이다.

- Root dependency와 lock, `huggingface-hub==0.36.2`, `hf-xet==1.6.0` 유지
- 유일한 변경은 Hub import 전 `HF_HUB_DISABLE_XET=1`
- `HF_HUB_ENABLE_HF_TRANSFER`, `HF_HUB_OFFLINE`, `HF_XET_HIGH_PERFORMANCE` 부재 고정
- 별도 cache·candidate·final·tracked evidence namespace와 one-shot durable marker
- Fixed `dataset_info` 1회, fixed `hf_hub_download` 1회만 허용
- Xet unavailable, regular HTTP 선택, warning 0, regular-file·size·SHA 일치가 모두 필요
- 모든 warning은 여전히 first-warning terminal이며 suppression·retry 금지
- Parquet import, row schema/value read, source index, downstream stage 금지

Contract author·verify는 standard library와 고정 local predecessor evidence만 사용한다. 이
단계에서는 Hub import, network/download, row read, preflight result 관찰, performance 계산을
실행하지 않는다. 실제 HTTP preflight는 이 계약을 별도 commit으로 먼저 고정한 뒤 구현할
fixed-path runner와 또 다른 one-shot 단계에서만 허용한다.

후속 clean descendant에는 이 계약을 그대로 소비하는 fixed-path runner를 구현했다. Command는
`verify-input --offline`, online `run --confirm-preflight`, `verify --offline` 세 개로 고정하고
source/revision/cache/output path override를 제공하지 않는다. Hub import와 network보다 marker를
먼저 durable write하며, first-warning terminal, candidate/cache orphan no-retry, report-only final의
evidence-only 복구, exclusive final rename과 evidence no-clobber를 강제한다. Runner 구현·테스트
단계에서는 production Hub import, metadata/download, Parquet/row read와 downstream performance를
실행하지 않는다.

Clean runner commit에서 one-shot `run --confirm-preflight`를 정확히 한 번 실행한 결과
`http-preflight-passed`로 종료됐다. `HF_HUB_DISABLE_XET=true`, Xet unavailable,
`selected_transport=regular-http`, warning count 0을 확인했고, downloaded blob은 remote metadata와
같은 `513,056` bytes 및 SHA-256 `d8e4997b…`였다. 이 성공은 transport와 file identity만 확정하며
Parquet row count·schema·value나 official-test performance를 확정하지 않는다. 원 v1 campaign은
재실행하지 않으며 verified blob의 후속 사용은 새 versioned contract를 먼저 요구한다.

`qwen3_1_7b_single_hop_official_test_source_index.v2.json`은 그 verified blob을 처음 열기 전에
offline source-index campaign을 별도 version으로 사전등록한다.

- 입력은 fixed revision·snapshot·blob path, `513,056` bytes, SHA-256 `d8e4997b…` 하나만 허용
- PyArrow `21.0.0`, exact 10-column Arrow schema, null 0, strict JSON decode를 고정
- Source order를 보존한 2,250행·15 environments·easy/medium/hard 각 750·45 groups 기대값
- Blob 검증 → schema/null 검사 → full row decode → invariant 검사 → local index build 순서
- PyArrow import·row read 전에 durable marker를 fsync하고 first-warning terminal 적용
- 새 v2 candidate/final/evidence path, attempt 1회, crash/orphan no-retry, no-clobber publish
- Raw row와 per-row ID는 ignored local index만 허용하고 tracked evidence는 count·digest만 허용
- Qwen preflight, label/feature materialization, prediction, metric, official performance 금지

이 config의 2,250행과 group inventory는 아직 local 측정 결과가 아니라 실행 전에 고정한 기대값이다.
Contract author·verify는 blob 바이트의 SHA-256만 확인하며 PyArrow를 import하거나 Parquet을 열지
않는다. 실제 첫 row access는 이 계약 commit의 clean descendant에서 별도 fixed-path runner를 먼저
구현·검증한 뒤에만 허용한다.

그 fixed-path runner는 후속 clean descendant 단계에서 구현됐다. `verify-input`, `index`, `verify`
세 command와 고정 source/output path만 제공하고, `index`에만 `--confirm-source-access`를 요구한다.
Durable marker 전에는 PyArrow·row parser를 import하지 않으며, marker 뒤 contract의 다섯 operation을
정확한 순서로 실행한다. Success index의 raw row는 ignored local JSON에만 두고 terminal report와
tracked evidence에는 count·digest·파일 reference만 저장한다. Synthetic Parquet 회귀만 실행했으므로
production 2,250행·schema·group inventory는 다음 one-shot stage 전까지 미관찰 상태다.

Clean runner commit에서 production `index`를 정확히 한 번 실행한 결과 `source-index-passed`로
종료됐다. 실제 Arrow schema는 사전등록한 10개 column과 같았고 null은 0이었다. Strict decode된
2,250행은 15 environments 각 150행, easy/medium/hard 각 750행, 45 category/environment/difficulty
groups 각 50행으로 구성됐으며 ID는 unique exact integer이고 `multi_step=false`였다. Warning은 0개다.
Raw local index는 Git에서 제외하고, tracked evidence에는 count·digest와 local file reference만 남겼다.
Qwen, label/feature materialization, prediction, metric, official-test performance는 아직 실행하지 않았다.
동일 source-index v2는 재실행하지 않으며 후속 Qwen 단계에는 새 versioned 계약이 필요하다.

`qwen3_1_7b_single_hop_official_test_materialization.v2.json`은 성공한 source-index v2를 Qwen
label/feature materialization에 연결하기 전에 별도 namespace로 사전등록한다. 029의 official-test
materialization 정책을 바꾸지 않고 다음 실행 계획을 exact JSON으로 고정한다.

- Source index/report/evidence SHA와 2,250행 source/task-ID/group order digest를 exact anchor로 사용
- UTF-8 오름차순 environment 15개 각각의 canonical first row를 preflight로 선택
- `(category, environment, difficulty)` 오름차순 45 groups, group 안 source order, 20/20/10행으로 총 135 shards
- Qwen revision `70d244cc…`, MPS FP16, eager attention, greedy label protocol, `[29,2048]` FP32 feature를 train과 동일하게 적용
- Label `0/1/null`을 그대로 보존하고 manual exclusion·backfill·재할당·truncation 금지
- Preflight/labels/features/readiness 각각 durable marker, attempt 1회, first-warning terminal, candidate/orphan no-retry
- 각 stage evidence를 별도 clean descendant commit으로 고정한 뒤에만 다음 marker 허용
- Readiness evidence commit 전후 prediction, metric, threshold change, refit, official performance 관찰 금지

Contract author는 이미 local ignored artifact인 source index를 읽어 raw-free plan을 도출했다. Tracked
config에는 raw instruction·answer·tools와 2,250개 ID 배열을 넣지 않고 15개 preflight reference,
shard별 count와 digest만 둔다. Contract author/verify는 Qwen·tokenizer·numeric package를 import하지
않고 label/feature/prediction/metric을 실행하지 않는다. 후속 clean descendant에서는 이 계약이 고정한
두 source path에 fixed-path runner를 구현했다. Runner 검증은 2행 synthetic fixture만 사용했고 production
15-row preflight, 2,250행 label/feature, prediction·metric은 실행하지 않았다. 다음 단계는 runner commit 뒤
`verify-input --offline`을 통과하고 one-shot preflight를 정확히 한 번 실행하는 것이다.

실제 one-shot preflight는 durable marker 후 official-test ID `11501`을 train 전용 ordinal `1..20`으로
검증하는 source-domain mismatch때문에 `label-operation`에서 terminal failure로 종료됐다. 동일 v2는
재시도하지 않으며 Qwen model weight·generation·label·feature·prediction·metric은 실행되지 않았다.
후속 변경은 과학적 정책이 아니라 official-test `501..550` ordinal과 기존 shard-local validator의
ID domain을 연결하는 결정적 adapter 한 개로 한정한 별도 versioned 계약으로 사전등록한다.

`qwen3_1_7b_single_hop_official_test_materialization.v3.json`은 그 adapter만 사전등록한다.
Actual source 45 groups 각각의 ordinal `501..550`을 검증하고 preflight 1개와 full shard 135개에 대한
original/transient mapping digest를 raw-free로 고정했다. 실행기는 각 operation 직전에만
`prefix+501..550 → prefix+1..row_count`를 적용하고, Qwen 결과의 task ID·source hash를 original로
복원한 후에만 저장해야 한다. Prompt, tool schema, model/runtime, generation/label, feature, null,
preflight/shard membership, readiness·selection·threshold·no-refit 정책은 v2와 같다. 이 계약 작성 단계에서
adapter·model/tokenizer·label/feature·prediction/metric은 실행하지 않았다.

후속 fixed-path runner는 계약이 예약한 두 source path에 구현됐다. V2의 transaction·artifact
validator를 v3 namespace로 복제하고 production Qwen operation에만 adapter를 삽입했다. Synthetic
검증은 mapping이 task의 ID 외 필드를 바꾸지 않는 것, transient task가 train validator를 통과하는
것, preflight Qwen ID 정렬 후에도 report/tensor가 original order로 복원되는 것, transient ID가 success·failure
artifact에 남지 않는 것을 확인했다. Production preflight와 Qwen/model/label/feature/metric은 이 구현
단계에서 실행하지 않았다.
