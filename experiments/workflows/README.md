# Workflow results

사전등록된 orchestration workflow의 raw-free aggregate evidence를 둔다. Local per-row state와 node trace는
`experiments/local/`에만 두며 Git으로 추적하지 않는다.

`counting_env_langgraph_replay.v1.json`은 frozen CountingEnv validation 55행의 threshold `0.5` decision과
기존 routing-pilot action outcome을 LangGraph direct/tool/fallback path로 replay한 결과다. Model generation이나
tool execution을 다시 수행하지 않았고 threshold winner도 선택하지 않았다. 따라서 이 파일은 orchestration
integration evidence이지 unbiased performance 또는 live end-to-end agent evidence가 아니다.

같은 basename의 `.md`는 JSON evidence를 input hash에 고정해 렌더링한 Mermaid graph와 count table이다. 새 graph
invoke, metric evaluation 또는 threshold recommendation을 포함하지 않는다.
