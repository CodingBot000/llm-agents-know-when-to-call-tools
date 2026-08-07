# Scripts

사람이 실행하는 command-line entry point를 둘 위치다.

스크립트에는 핵심 연구 로직을 직접 넣지 않는다. argument와 config를 읽고 `agent_tool_reliability` package의 기능을 호출하는 얇은 진입점으로 유지한다.
