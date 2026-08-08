# Isolated execution environments

이미 생성한 artifact의 provenance를 보존하면서 후속 단계에만 필요한 dependency를
추가하기 위한 실행환경을 둔다.

## `probe/`

`probe/`는 Phase 1-H linear-probe 학습·검증 전용 환경이다. 기존 root
`uv.lock`은 Phase 1-G materialization evidence가 생성 시점 dependency로
고정하므로 변경하지 않는다. Probe 환경은 별도의 `pyproject.toml`,
`.python-version`, `uv.lock`을 사용한다.

- Python `3.11.15`
- macOS arm64
- uv `0.11.19`
- wheel-only (`no-build=true`)
- scikit-learn `1.9.0`과 exact transitive package pins
- local project package를 설치하지 않음 (`package=false`)

환경을 준비하고 offline 상태를 확인하는 명령은 다음과 같다.

```bash
uv lock --project environments/probe --check --offline --no-build \
  --python 3.11.15
uv sync --project environments/probe --locked --offline --no-build \
  --python 3.11.15 --check
uv run --project environments/probe --locked --offline --no-build \
  --python 3.11.15 python -c "import sklearn; print(sklearn.__version__)"
```

Cold machine에서는 필요한 wheel을 먼저 검증된 network 단계에서 cache에 넣어야
한다. Offline 실행은 cache에 없는 package를 몰래 다운로드하거나 source에서 build하지
않고 실패한다.

Probe code는 repository root에서 실행하며 `src/`를 명시적으로 import path에 추가한다.
Probe 실행기는 result evidence에 이 환경의 project·lock·Python pin, 실제 import한
project source, 그리고 고정 Phase 1-G input 5개 파일의 hash를 함께 기록한다.
