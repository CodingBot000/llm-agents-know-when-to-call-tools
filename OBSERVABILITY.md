# Runtime observability and memory accounting

이 프로젝트의 긴 Qwen/MPS 실행은 wall time과 **서로 다른 메모리 단위**를 함께 기록해야 한다. Activity Monitor의 한 숫자만
보고 Python이 실제 RAM을 그만큼 동시에 점유했다고 결론내리지 않는다.

## 네 값은 서로 다르다

| 값 | 의미 | 주의점 |
|---|---|---|
| `rss_bytes` | sample 순간 process가 resident한 memory의 OS 추정치 | shared page와 unified-memory accounting은 도구마다 다를 수 있다 |
| `virtual_size_bytes` | process에 예약·mapping된 virtual address space | 실제 resident RAM이 아니며 physical RAM보다 클 수 있다 |
| `peak_rss_bytes` | 현재 process lifetime의 resident high-water mark | 현재 사용량이 아니고 외부 PID에는 `getrusage`로 구할 수 없다 |
| `physical_memory_bytes` | 설치된 physical memory | process limit이나 현재 available memory와 같지 않다 |

과거에 Activity Monitor에서 보인 Python 3.11의 `99GB`는 당시 RSS/virtual size/pressure/swap/driver counters를 함께
보존하지 않았으므로 정확한 원인을 소급 확정할 수 없다. 가능한 설명에는 큰 virtual mapping, allocator reservation,
compressed/swap page, shared mapping, Apple unified-memory/MPS driver accounting 차이가 있다. 이는 후보 설명이지 측정된 원인이
아니다.

작은 현재-process snapshot에서도 64GiB Mac에서 virtual size는 `445,776,068,608` bytes였지만 RSS는
`20,332,544` bytes였다. 이 관찰은 virtual size가 physical memory보다 클 수 있음을 보여주는 예시일 뿐, 과거 99GB 표시의
정체를 증명하지 않는다.

## 사용법

```bash
# 현재 짧은 Python process의 RSS/VSZ/peak/physical memory
uv run --locked --offline python scripts/observe_resources.py snapshot --offline

# 이미 실행 중인 PID를 1초 간격으로 60번 sample
uv run --locked --offline python scripts/observe_resources.py sample \
  --offline --pid 12345 --sample-count 60 --interval-seconds 1

# 해석 규칙만 출력
uv run --locked --offline python scripts/observe_resources.py explain --offline
```

외부 PID sampling은 observed RSS/VSZ maximum을 남기지만 process 자체 `peak_rss_bytes`는 제공하지 않는다. 긴 command의 정확한
process high-water mark와 wall time은 macOS에서 `/usr/bin/time -l <command>`도 함께 사용한다. MPS allocator/driver
세부값이 필요하면 해당 run contract에 PyTorch telemetry를 별도로 사전등록해야 하며, 이 stdlib observer는 PyTorch를 import하지
않는다.

## 검증 경계

`scripts/check.py`는 두 범위를 의도적으로 구분한다.

- `portable`: clean checkout에서도 존재하는 tracked source/evidence만 사용하는 explicit module 19개, 현재 116 tests
- `full`: local ignored experiment artifacts까지 가진 연구 workstation에서 unit/integration discovery 전체 실행

```bash
uv run --locked --offline python scripts/check.py portable --offline
uv run --locked --offline python scripts/check.py full --offline
```

`.github/workflows/ci.yml`은 Ubuntu clean checkout에서 `portable` 경계를 실행한 뒤 Git checkout 자체의 diff/status가
깨끗한지 별도 확인한다. Source export에는 `.git/`가 없어도 portable compile/test가 동작한다. Local ignored artifact가
필요한 테스트를 hosted CI가 실행했다고 과장하지 않는다. Workflow는 Python `3.11.15`, uv `0.11.19`, locked dependency를
사용한다.
