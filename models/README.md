# Model artifact contracts

Model weight는 이 directory에 저장하지 않는다. 고정 source를 다시 찾고
검증하기 위한 작은 metadata만 Git으로 추적한다.

- `manifests/`: repository revision, file size/hash, architecture와 tokenizer 계약
- `notices/`: upstream license 근거와 local redistribution/tracking 경계

실제 Qwen file은 ignored `data/cache/huggingface/hub/`에 있고, local smoke
report는 ignored `experiments/local/`에 생성한다.
