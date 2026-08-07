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

향후 작은 synthetic smoke fixture와 dataset manifest는 재현성을 위해 Git에 포함할 수 있다. 정확한 위치와 schema는 Phase 1에서 정한다.
