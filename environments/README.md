# Isolated execution environments

이미 생성한 artifact의 provenance를 보존하면서 후속 단계에만 필요한 dependency를
추가하기 위한 실행환경을 둔다.

## `probe/` — 보존된 v1 환경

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

`probe/`는 NumPy 2.2.6에서 종료된 `linear_probe_v1`과 one-shot warning diagnostic의
immutable runtime evidence다. NumPy를 이 환경 안에서 upgrade하거나 기존 lock을 다시 만들지
않는다.

## `probe_v2/` — NumPy-only correction 환경

`probe_v2/`는 failure-informed `linear_probe_v2`를 위한 별도 환경이다. Python, platform,
uv, build 정책과 dependency version을 v1과 같게 유지하고 scientific/runtime 변수는 NumPy만
`2.2.6`에서 `2.3.1`로 변경한다.

| 항목 | v1 `probe/` | v2 `probe_v2/` |
|---|---|---|
| Python / platform / uv | 3.11.15 / macOS arm64 / 0.11.19 | 동일 |
| NumPy | 2.2.6 | 2.3.1 |
| scikit-learn / SciPy | 1.9.0 / 1.17.1 | 동일 |
| joblib / narwhals | 1.5.3 / 2.24.0 | 동일 |
| Safetensors / threadpoolctl | 0.5.3 / 3.6.0 | 동일 |
| Package/build 정책 | `package=false`, `no-build=true` | 동일 |

```bash
uv lock --project environments/probe_v2 --check --offline --no-build \
  --python 3.11.15
uv sync --project environments/probe_v2 --locked --offline --no-build \
  --python 3.11.15 --check
uv pip check --python environments/probe_v2/.venv/bin/python
```

이 명령은 lock과 설치 일관성만 확인한다. v2 계약 commit 전후의 성능 수치를 만들지 않으며,
사전등록한 `identity(15) @ identity(15)` numerical preflight도 실행하지 않는다. 실제
preflight는 commit 뒤 durable one-shot transaction으로 한 번만 수행하고, warning 0개와 exact
identity가 확인돼야 production training으로 넘어갈 수 있다. Preflight 실패·crash 뒤에는 자동
재시도하거나 output을 덮어쓰지 않는다.

## `workflow/` — LangGraph orchestration 환경

`workflow/`는 Phase 6의 deterministic routing workflow 전용 환경이다. 기존 root·probe lock을 변경하지 않고
Python `3.11.15`, uv `0.11.19`, LangGraph `1.2.9`와 exact transitive resolution을 별도 lock에 고정한다.
`package=false`, `no-build=true`, macOS arm64 정책을 사용한다.

```bash
uv lock --project environments/workflow --check --offline --no-build \
  --python 3.11.15
uv sync --project environments/workflow --locked --offline --no-build \
  --python 3.11.15 --check
uv pip check --python environments/workflow/.venv/bin/python
```

계약 작성 단계에서는 import compatibility만 확인했고 `StateGraph`를 만들거나 invoke하지 않았다. 실제 graph는
별도 runner commit과 synthetic 검증 뒤 고정 CountingEnv replay에서만 one-shot으로 호출한다.

Runner와 synthetic workflow suite는 다음처럼 이 환경에서 실행한다.

```bash
PYTHONPATH=src uv run --project environments/workflow --locked --offline --no-build \
  --python 3.11.15 python -m unittest discover -s tests/workflow -p 'test_*.py' -v
```

## `live_multistep/` — bounded live tool pilot 환경

`live_multistep/`는 frozen Phase 7 probability/feature metadata를 읽으면서 LangGraph로 actual bounded Calculator tool을 실행하는
후속 pilot 전용이다. 기존 root·probe_v2·workflow lock을 합치거나 변경하지 않는다.

- Python `3.11.15`, uv `0.11.19`
- LangGraph `1.2.9`
- NumPy `2.3.1` — Phase 7 saved-probe scoring runtime과 일치
- PyArrow `21.0.0`, Safetensors `0.5.3` — fixed source/tensor read
- macOS arm64, wheel-only, project package 미설치

Environment 생성 자체는 source row와 prediction value를 읽지 않는다. Live population, metric, tool policy는 이 lock의 clean commit
뒤 별도 preregistration에서 고정한다.

```bash
uv lock --project environments/live_multistep --check --offline --no-build \
  --python 3.11.15
uv sync --project environments/live_multistep --locked --offline --no-build \
  --python 3.11.15 --check
uv pip check --python environments/live_multistep/.venv/bin/python
```
