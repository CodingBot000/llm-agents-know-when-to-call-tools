# Workflow configs

이미 고정된 router decision을 실제 orchestration graph에 연결하기 전에 state, node, conditional edge,
fallback, retry, trace와 persistence 규칙을 사전등록한다.

`qwen3_1_7b_counting_langgraph_replay.v1.json`은 CountingEnv validation 55행의 기존 threshold `0.5`
probe decision과 routing-pilot action outcome을 사용한다. Threshold를 결과에 맞춰 다시 선택하거나 model/tool을
다시 실행하지 않는다. Direct failure는 사후에 tool route로 바꾸지 않고, tool failure는 retry 없이 abstain으로
종료한다. 따라서 이 단계는 LangGraph integration을 검증하는 deterministic replay이며 새 성능 추정이 아니다.
