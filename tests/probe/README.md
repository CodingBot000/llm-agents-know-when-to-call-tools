# Probe Tests

Root materialization 환경과 분리한 `environments/probe`와 `environments/probe_v2`에서 각각 실행하는 synthetic linear-probe 테스트다.

- Phase 1-G의 실제 900행을 읽거나 fit하지 않는다.
- FP64 C-order flatten, train-only scaler, 여섯 fresh classifier, warning·미수렴 전체 실패, q12 선택 순서를 검증한다.
- Validation 값을 바꿔도 scaler와 candidate coefficient가 변하지 않는 leakage trap을 포함한다.
- 첫 fit 전 durable marker, crash/orphan 보존, directory 단위 atomic publish, evidence-only resume와 no-fit strict replay를 검증한다.
- Checkpoint는 metadata 없는 exact 8 tensors이며 tracked evidence에는 ID 배열·label·prediction·coefficient·hidden/raw text를 넣지 않는다.
- 별도 warning diagnostic은 frozen 14-operation 순서, first-warning 즉시 종료, warning metadata 정규화, marker-before-numeric, crash/orphan no-retry, report-only directory publish와 evidence-only resume를 synthetic 입력으로 검증한다. 실제 900행 diagnostic numerical path는 이 suite에서 실행하지 않는다.
- 별도 `probe_v2` suite는 production과 겹칠 수 없는 temp namespace와 tiny synthetic data만 사용해 one-shot preflight/training, Git evidence commit gate, first-warning terminal, checkpoint/report no-clobber, crash/orphan recovery, raw-free exact schema, dataset·subgroup·count·confusion·Q12 selection 결속을 검증한다. 실제 `identity(15) @ identity(15)`와 602/167행 production fit은 실행하지 않는다.
- Official-test suite는 tiny synthetic label·feature·saved-parameter fixture로 C-order flatten, threshold equality, null 제외, confusion algebra를 검증한다. 실제 2,250행 source, Qwen generation·hidden extraction, official prediction·metric은 읽거나 실행하지 않는다.
- Official-test v2 handoff suite는 temp namespace에서 marker-before-prediction, warning/crash no-retry, no-clobber, evidence-only recovery와 saved-parameter strict replay를 검증한다. Production v3 tensor와 official metric은 이 suite에서 실행하지 않는다.
- Probe-vs-native comparison suite는 tiny paired rows로 common population, decision/correctness cells, exact McNemar, native-null slice, marker/no-retry와 evidence-only recovery를 검증한다. Production checkpoint·feature·native records는 읽지 않는다.

```bash
PYTHONHASHSEED=17 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  uv run --project environments/probe --locked --offline --no-build --python 3.11.15 \
  python -m unittest -v tests.probe.test_probe_training \
    tests.probe.test_probe_training_artifacts tests.probe.test_probe_warning_diagnostic
```

NumPy 2.3.1 v2 전용 synthetic suite는 별도 환경에서 실행한다.

```bash
PYTHONPATH=src PYTHONHASHSEED=17 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
  uv run --project environments/probe_v2 --locked --offline --no-build --python 3.11.15 \
  python -m unittest -v tests.probe.test_probe_training_v2 \
    tests.probe.test_probe_official_test \
    tests.probe.test_probe_official_test_v2 \
    tests.probe.test_probe_vs_native_comparison
```
