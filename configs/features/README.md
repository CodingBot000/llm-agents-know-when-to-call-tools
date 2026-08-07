# Feature extraction protocols

Label 생성 prompt와 분리된 hidden-state 입력·layer·token 위치·저장 계약을
고정한다. Prompt 원문 중 project-authored policy 외의 upstream instruction,
rendered prompt, token ID array와 hidden float 값은 tracked config에 저장하지
않는다. 마지막 boundary token ID 한 개만 위치 계약 검증용 scalar로 기록한다.

Phase 1-E artifact는 `experiments/local/`에만 저장하고, tracked evidence에는
shape·dtype·ID·hash와 검증 경계만 기록한다.

Safetensors header metadata는 비결정적 map 순서와 raw text 은닉 가능성을
없애기 위해 허용하지 않는다. 형식 정보는 tracked protocol과 report에 둔다.
