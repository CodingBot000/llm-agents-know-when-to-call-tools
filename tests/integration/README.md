# Integration Tests

여러 컴포넌트를 실제 흐름으로 연결하는 테스트를 둘 위치다.

현재는 다음 경계를 검증한다.

- synthetic Parquet으로 When2Tool strict decode와 12개 선택 pipeline
- synthetic tokenizer와 synthetic 입력을 이용한 deterministic tokenization 규칙
- 실제 weight 대신 tiny synthetic Qwen3를 이용한 CPU full-forward 연결성
- Tiny synthetic Qwen3와 scripted tokenizer를 이용한 greedy label-generation 연결성, tool 실행 0과 raw-output 비저장 경계

고정 Qwen tokenizer·실제 12개 입력, 3.8 GiB가 넘는 weight download와 MPS 실행은 기본 test suite에서 제외하고 opt-in CLI smoke로 분리한다. Hidden-state 반환은 아직 검증 대상이 아니며 label generation에서는 반환되지 않는다고 검사한다.
