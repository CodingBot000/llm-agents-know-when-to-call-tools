# Docker portable verification

이 image의 역할은 GPU/MPS production experiment를 container에서 다시 실행하는 것이 아니다. Git에 추적되는 source와 raw-free
evidence만으로 `scripts/check.py portable --offline` 경계를 Linux CPU에서 재현하는 것이다.

## 현재 상태

Dockerfile과 build-context/privacy boundary는 구현·정적 검증됐다. Local image build/run 결과는 이 scaffold를 clean commit한
뒤 별도 단계에서 측정한다. 따라서 아직 “Docker build PASS”라고 주장하지 않는다.

## 고정된 build 입력

| Component | Fixed reference |
|---|---|
| Python | `python:3.11.15-slim-bookworm@sha256:d29f48a31a8b408ed19272ca1e7b10ebae13b240a27e862d3d4217c528e2e0c3` |
| uv | `ghcr.io/astral-sh/uv:0.11.19@sha256:b46b03ddfcfbf8f547af7e9eaefdf8a39c8cebcba7c98858d3162bd28cf536f6` |
| Linux `ps` | Debian Bookworm `procps=2:4.0.2-3` |
| Python packages | committed `uv.lock`, `uv sync --locked --no-install-project` |

두 image digest는 각각 Linux `amd64`와 `arm64` manifest를 포함한다. `procps`는 resource snapshot integration test가 실제 `ps`를
호출하므로 필요하다. Direct package version은 고정했지만 Debian repository transport와 transitive OS package archive 전체를
별도 snapshot repository로 고정한 것은 아니다.

## Build와 run

Clean commit에서 `<commit-sha>`와 `<short-sha>`를 실제 값으로 바꾼다.

```bash
docker build \
  --build-arg SOURCE_REVISION=<commit-sha> \
  --tag agent-research-portable:<short-sha> \
  .

docker run --rm --network none agent-research-portable:<short-sha>
```

Build의 마지막 `RUN` 자체도 `--network=none`에서 portable suite를 실행한다. Runtime `CMD`는 `uv sync`나 package download를
하지 않고 이미 설치된 `/opt/venv` Python으로 같은 suite를 반복한다. Container는 numeric non-root user `65532:65532`로
실행된다.

## Build context와 privacy

`.dockerignore`는 먼저 `**`로 전부 제외한 뒤 필요한 tracked-style 경로만 다시 허용한다. 포함 대상은 root Markdown,
config, metadata/notice, committed raw-free experiment artifact, model manifest/notice, source, scripts, tests뿐이다.

다음은 context에 포함되지 않는다.

- `.git`, `.venv`, `environments/`
- ignored `docs/` learning history
- `data/raw`, `data/processed`, `data/cache`
- `experiments/local`
- downloaded model weight와 local checkpoint/tensor

Canonical build 전에는 Git status가 clean이어야 한다. `.dockerignore`가 임의의 future untracked file을 “Git tracked인지” 판별할
수는 없으므로 clean-worktree 조건이 context whitelist와 함께 필요하다.

## 범위 밖

- Apple MPS, CUDA 또는 GPU inference
- ignored local artifact가 필요한 full suite
- Phase 12/official-test/benchmark production command 재실행
- Multi-platform image publish
- Hosted GitHub Actions의 실제 성공 관찰
