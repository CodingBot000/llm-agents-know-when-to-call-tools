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

## Agent trace contract

Phase 13의 runtime trace를 쓰기 전에 [`configs/observability/agent_trace.v1.json`](configs/observability/agent_trace.v1.json)으로
형식과 privacy boundary를 먼저 고정했다. Roadmap의 `trace_id`, `task_id`, `query`, `probe_probability`, `route`, `tool`,
`tool_latency_ms`, `tool_result`, `verifier`, `retry_count`, `final_status`, `tokens`에 `schema_version`을 더한 13개 exact field를
사용한다.

- `direct`: `tool`, `tool_latency_ms`, `tool_result`가 모두 null
- `tool`: non-empty `tool`, finite/non-negative latency, object `tool_result`
- per-trace record: `experiments/local/phase13/agent_traces_v1/`에만 exclusive no-clobber 저장
- Git: query·task ID·trace ID·tool result가 있는 개별 trace 금지; 향후 summary도 count·latency aggregate·hash만 허용
- validation: strict JSON, NaN/Infinity 거부, bool/integer 구분, nested credential-like key 검사

Contract 사전등록 단계에서는 production trace, 기존 local trace read, agent/model, tool, performance metric이 모두 0회였다.
그 clean contract commit의 descendant에서 validator와 local persistence를 구현했지만 실제 workflow adapter는 아직 연결하지
않았다. 구현 테스트는 저장소 밖 synthetic trace만 사용하므로 production trace write와 기존 local trace read도 계속 0회다.

후속 adapter contract는 workflow event를 trace로 바꾸는 의미도 구현 전에 고정한다. Caller가 trace ID와 monotonic timestamp를
제공하고 adapter가 latency/token 합만 계산하도록 해 clock·UUID·workflow·persistence dependency를 넣지 않는다. Contract 단계에는
adapter implementation과 production trace가 없다.

Contract descendant의 adapter는 exact event field·bounded counter·timestamp order를 검사하고 latency/token을 고정식으로 계산한 뒤
기존 trace validator에 위임한다. Direct/tool/abstain synthetic event와 repository 밖 `0700`/`0600` private store 연결을
검증했다. Adapter 자체는 file write를 하지 않으며 production trace root는 계속 absent다.

과거 CountingEnv replay에는 새 event contract가 요구하는 query, 실제 probability, monotonic timestamp와 input/output token이
없다. 이를 `0` 또는 추정값으로 소급 채우면 측정 trace가 아니므로 금지한다. Production trace는 event를 실행 시점에 capture하는
새 workload contract 뒤에만 허용한다.

첫 workflow binding contract는 direct success, tool success, tool failure→abstain 세 synthetic path만 다룬다. 실제 pure tool과
LangGraph를 사용하지만 task/reliability 성능을 주장하지 않으며, marker가 first workflow/tool operation보다 먼저 내구화돼야 한다.
Root에 LangGraph가 없는 import failure 뒤 V2가 isolated workflow environment와 runtime test 위치를 고정했으며 behavior policy는
변경하지 않았다.

V2 runner synthetic tests는 actual LangGraph와 pure tool을 사용해 3 trace를 temporary private root에 저장하고 strict replay했다.
Production `verify-input`은 state `start`이며 trace write는 아직 0회다.

그 clean runner의 one-shot은 private trace 3개를 만들었고 structural verify와 strict replay가 PASS했다. Raw-free evidence에는
case role/count/hash와 latency aggregate만 있으며 query/task/trace ID/tool result는 없다.

Live pilot contract는 attempted step마다 trace 하나를 만들고 terminal skip 뒤 later trace를 만들지 않도록 고정했다. Input token은
Phase7 fixed tensor, output token 0은 새 generation이 실제로 없다는 의미다.

Live runner는 terminal route 이후 later trace를 만들지 않으며, synthetic all-tool/direct/mismatch 경로에서 trace count와 fixed
denominator가 분리됨을 검증했다. Production trace는 runner clean commit 전 0회다.

Live one-shot은 attempted step 5개에 trace 5개를 추가했다. Terminal skip 뒤 later trace가 없는 것이 contract와 일치하며 기존
integration trace 3개와 함께 private root에는 총 8개가 있다. Raw-free evidence에는 aggregate와 hash만 남는다.
외부 telemetry backend는 선택 사항이며 현재는 network access나 새 dependency를 요구하지 않는다.

```bash
# stdin의 trace 한 건을 검증만 하고 raw field를 출력하지 않는다.
uv run --locked --offline python scripts/validate_agent_trace.py validate --offline < trace.json

# 같은 입력을 fixed ignored local root에 한 번만 저장한다.
uv run --locked --offline python scripts/validate_agent_trace.py \
  store --offline --confirm-store < trace.json

# trace ID에 대응하는 local final을 수정 없이 검증한다.
uv run --locked --offline python scripts/validate_agent_trace.py \
  verify --offline --trace-id 0123456789abcdef0123456789abcdef
```

`store`는 trace root `0700`, final file `0600`을 요구한다. Candidate를 fsync한 뒤 hard link로 final을 exclusive publish하며,
중간 실패 candidate와 기존 final을 자동 삭제하거나 덮어쓰지 않는다. CLI 성공 summary는 file hash와 operation flag만 출력하고
trace ID·query·task ID·tool result를 되돌려 출력하지 않는다. 위 `trace.json`도 설명용 이름일 뿐이며 실제 입력 파일은 Git에
추적하지 않는 임시/private 위치에 두거나 stdin pipe로 바로 전달해야 한다.

## 검증 경계

`scripts/check.py`는 두 범위를 의도적으로 구분한다.

- `portable`: clean checkout에서도 존재하는 tracked source/evidence만 사용하는 explicit module 32개, 현재 218 tests
- `full`: local ignored experiment artifacts까지 가진 연구 workstation에서 unit/integration discovery 전체 실행

```bash
uv run --locked --offline python scripts/check.py portable --offline
uv run --locked --offline python scripts/check.py full --offline
```

`.github/workflows/ci.yml`은 Ubuntu clean checkout에서 `portable` 경계를 실행한 뒤 Git checkout 자체의 diff/status가
깨끗한지 별도 확인한다. Source export에는 `.git/`가 없어도 portable compile/test가 동작한다. Local ignored artifact가
필요한 테스트를 hosted CI가 실행했다고 과장하지 않는다. Workflow는 Python `3.11.15`, uv `0.11.19`, locked dependency를
사용한다.
