# Label Protocols

Tool 필요성 label을 만들 때 사용한 model·dataset·prompt·tool schema·generation·parser·판정 규칙을 고정한다.

`qwen3_1_7b_calculator12_local_no_tool.v1.json`은 official vLLM/BF16 결과가 아니다. 고정 Qwen3-1.7B를 Transformers/MPS FP16에서 greedy generation으로 실행하는 local engineering adaptation이다. Prompt·tool schema·parser는 독립 작성했으며 fixed reference source와 동등하다고 주장하지 않는다. 실제 instruction, gold answer, rendered prompt, token ID와 decoded output은 포함하지 않고 hash와 count만 기록한다.
