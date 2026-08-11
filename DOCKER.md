# Docker portable verification

이 image의 역할은 GPU/MPS production experiment를 container에서 다시 실행하는 것이 아니다. Git에 추적되는 source와 raw-free
evidence만으로 `scripts/check.py portable --offline` 경계를 Linux CPU에서 재현하는 것이다.

## 현재 상태

**Docker local build/run PASS.** Correction commit `19730d8a567218abefb9c7f8f1df0e94da2522b4`의 clean source로
`linux/arm64` image를 만들었고, build-time과 runtime의 network-none portable suite가 각각 `164/164` PASS했다. Raw-free
결과는 [`phase14_docker_portable_verification.v1.json`](experiments/manifests/phase14_docker_portable_verification.v1.json)에
고정했다.

최초 scaffold commit의 build는 context가 최소 `3.86 GB`까지 증가해 중단했고 image가 만들어지지 않았다. 부모 whitelist
경계를 별도 commit에서 고친 뒤 corrected context는 `8.58 MB`로 관찰됐다. 실패 commit을 amend하거나 이전 실행을 성공으로
바꾸지 않았다.

## 측정된 local 결과

| 항목 | 결과 |
|---|---|
| Source commit / tree | `19730d8a…` / `ac22e06a…` |
| Build context | BuildKit 표시 `8.58 MB` |
| Build-time check | `--network=none`, portable `164/164` PASS |
| Runtime check | `docker run --rm --network none`, portable `164/164` PASS |
| Image | `linux/arm64`, `254,479,059` bytes, digest `sha256:04d8d91d…` |
| Runtime identity | user `65532:65532`, fixed portable offline `CMD` |
| Forbidden path audit | 9개 경로 모두 absent |

Build-time test 뒤 image 안에 Python이 생성한 `__pycache__` directory 12개는 관찰됐다. 이는 source context에서 들어온 local
cache가 아니라 image 안 검증 실행의 파생물이다. Sensitive/local artifact 경로 9개는 별도 filesystem audit에서 모두 absent였다.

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

`.dockerignore`는 먼저 `**`로 전부 제외한 뒤 필요한 tracked-style 경로만 다시 허용한다. `data`, `experiments`, `models`는
부모를 traversal용으로 허용한 직후 하위 전체를 다시 제외하고, 그 뒤 metadata/notice와 committed raw-free artifact 경로만
다시 허용한다. Root Markdown은 정확한 파일명으로만 허용한다. Source/scripts/tests를 다시 허용한 뒤에도 Python cache와
`egg-info`는 마지막 rule로 다시 제외한다.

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
