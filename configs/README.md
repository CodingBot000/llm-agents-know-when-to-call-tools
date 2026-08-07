# Configs

모델, probe 학습, 평가 조건을 재현 가능한 설정 파일로 관리할 위치다.

`models/`에는 고정 model/dataset manifest를 연결하는 tokenizer와 forward smoke 계약을 둔다. `labels/`에는 model-adaptive no-tool label의 prompt·generation·parser·판정 계약을 둔다. Prompt 원문, token ID, logits와 decoded output은 저장하지 않는다.

Probe layer, threshold와 평가 조건은 해당 단계에서 근거와 함께 추가한다. 아직 확인하지 않은 값을 미리 채우지 않는다.
