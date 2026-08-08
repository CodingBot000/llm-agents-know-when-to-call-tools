# Probe Tests

Root materialization 환경과 분리한 `environments/probe`에서만 실행하는 synthetic linear-probe 테스트다.

- Phase 1-G의 실제 900행을 읽거나 fit하지 않는다.
- FP64 C-order flatten, train-only scaler, 여섯 fresh classifier, warning·미수렴 전체 실패, q12 선택 순서를 검증한다.
- Validation 값을 바꿔도 scaler와 candidate coefficient가 변하지 않는 leakage trap을 포함한다.
- 첫 fit 전 durable marker, crash/orphan 보존, directory 단위 atomic publish, evidence-only resume와 no-fit strict replay를 검증한다.
- Checkpoint는 metadata 없는 exact 8 tensors이며 tracked evidence에는 ID 배열·label·prediction·coefficient·hidden/raw text를 넣지 않는다.
- 별도 warning diagnostic은 frozen 14-operation 순서, first-warning 즉시 종료, warning metadata 정규화, marker-before-numeric, crash/orphan no-retry, report-only directory publish와 evidence-only resume를 synthetic 입력으로 검증한다. 실제 900행 diagnostic numerical path는 이 suite에서 실행하지 않는다.

```bash
PYTHONHASHSEED=17 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  uv run --project environments/probe --locked --offline --no-build --python 3.11.15 \
  python -m unittest discover -s tests/probe -v
```
