# Scripts

사람이 실행하는 command-line entry point를 둘 위치다.

스크립트에는 핵심 연구 로직을 직접 넣지 않는다. argument와 config를 읽고 `agent_tool_reliability` package의 기능을 호출하는 얇은 진입점으로 유지한다.

현재 entrypoint:

- `diagnose_runtime.py`: 설치된 runtime package version, MPS capability, 선택한 device/dtype와 작은 tensor smoke 결과를 JSON으로 출력한다. Model이나 dataset은 내려받지 않는다.
- `prepare_when2tool_dataset.py`: 고정 revision의 When2Tool card/train shard만 내려받고, metadata-only manifest와 ignored 12-row processed artifact를 생성·검증한다.
- `prepare_qwen3_model.py`: 고정 revision의 Qwen3-1.7B metadata·artifact·license를 검증하고, verified dataset 입력을 tokenize한 뒤 opt-in full-model forward smoke와 ignored local report를 생성·검증한다. Download 뒤 단계는 `--offline`을 강제한다.
