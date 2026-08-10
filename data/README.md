# Data

When2Tool 재현 데이터와 ToolFailBench 외부 검증 데이터를 로컬에서 관리할 위치다.

원본 데이터 파일은 크기, license, 재배포 조건을 확인하기 전에는 Git에 추가하지 않는다. 데이터 도입 시 다음 정보를 기록한다.

- 출처 URL과 공식 여부
- dataset 이름과 version 또는 commit
- license와 재배포 조건
- 원본 checksum
- train/validation/test split 정의
- 전처리 과정과 생성된 파일의 lineage

다음 디렉터리는 로컬 artifact이므로 현재 `.gitignore` 대상이다.

- `data/raw/`: 다운로드한 원본
- `data/processed/`: 전처리로 생성한 데이터
- `data/cache/`: 다시 만들 수 있는 cache

추적하는 작은 provenance artifact는 다음 위치에 둔다.

- `data/manifests/`: source revision, checksum, 선택 ID와 row hash
- `data/notices/`: dataset card의 license 선언과 재배포 경계

When2Tool Phase 1-B 준비 명령:

```bash
uv run --locked python scripts/prepare_when2tool_dataset.py download
uv run --locked python scripts/prepare_when2tool_dataset.py prepare --offline
uv run --locked python scripts/prepare_when2tool_dataset.py verify --offline
```

`write-manifest`는 source contract를 의도적으로 갱신하는 authoring 명령이다. 일반 재현에서는 tracked manifest를 다시 쓰지 않고 `prepare` 또는 `verify`로 비교한다.

When2Tool Phase 1-F probe split 사전 고정 명령:

```bash
HF_HUB_OFFLINE=1 uv run --locked --offline python scripts/prepare_probe_split.py prepare --offline
HF_HUB_OFFLINE=1 uv run --locked --offline python scripts/prepare_probe_split.py verify --offline
```

- `data/manifests/when2tool_single_hop_probe_split.v1.json`: Git으로 추적하는 label-blind split 정책, count, source·assignment digest다. Upstream row text와 model label·hidden 값은 포함하지 않는다.
- `data/processed/when2tool/single_hop_probe_split_index.v1.json`: 900개 ID, 환경, difficulty, 역할, row semantic hash를 담는 상세 index다. 재생성 가능한 local artifact이므로 Git에서 제외한다.

현재 독립 실험 역할은 `train=708`, 환경 단위 `validation=180`, 이미 label을 관찰하고 개발에 사용한 `development_smoke=12`다. 전체 900행 label을 생성하기 전에 label 값을 역할 결정식에 넣지 않고 assignment를 고정했으며, 관찰된 12행은 우선 격리했다. 이는 전체 label·feature를 만들었다는 뜻이 아니므로 아직 probe를 학습하면 안 된다. 공개 코드의 train 900/test 2,250/no-validation 경로는 `official_as_coded`라는 별도 namespace로 유지한다. Official test row bytes는 이 단계에서 다운로드하거나 읽지 않았다.

Phase 7 multi-step 평가는 `single_hop` 행을 반복해서 만들지 않는다. 고정 revision의 별도 `multi_hop` config(train 180, test 450, 3-step chain)를 먼저 source contract로 고정하며, source-index 단계 전에는 두 Parquet의 row 값을 읽지 않는다.

Phase 7 source runner command:

```bash
uv run --locked --offline python scripts/materialize_when2tool_multihop_source.py verify-input --offline
uv run --locked python scripts/materialize_when2tool_multihop_source.py index --confirm-source-access
uv run --locked --offline python scripts/materialize_when2tool_multihop_source.py verify --offline
```

Runner 구현·synthetic 검증 commit과 실제 online `index` 실행은 분리한다. `index` 성공 뒤 raw Parquet와 row-hash index는 ignored local artifact로 남고, aggregate count/schema/hash만 `data/manifests/when2tool_multi_hop_source.v2.json`에 추적한다.

V2 one-shot index는 train 180/test 450, total 630행으로 통과했다. `CalculatorEnv`, `CodeExecutorEnv`, `RetrieverEnv`가 train 각 60/test 각 150이고 easy/medium/hard도 train 각 60/test 각 150이다. 9개 environment×difficulty group은 train 20/test 50행이며 모든 row가 `multi_step=true`, strict JSON 3-step이다. 이 결과는 source 자격 확인이며 probe/model 성능 결과가 아니다.
