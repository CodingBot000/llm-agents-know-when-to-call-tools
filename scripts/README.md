# Scripts

사람이 실행하는 command-line entry point를 둘 위치다.

스크립트에는 핵심 연구 로직을 직접 넣지 않는다. argument와 config를 읽고 `agent_tool_reliability` package의 기능을 호출하는 얇은 진입점으로 유지한다.

현재 entrypoint:

- `diagnose_runtime.py`: 설치된 runtime package version, MPS capability, 선택한 device/dtype와 작은 tensor smoke 결과를 JSON으로 출력한다. Model이나 dataset은 내려받지 않는다.
- `prepare_when2tool_dataset.py`: 고정 revision의 When2Tool card/train shard만 내려받고, metadata-only manifest와 ignored 12-row processed artifact를 생성·검증한다.
- `prepare_qwen3_model.py`: 고정 revision의 Qwen3-1.7B metadata·artifact·license를 검증하고, verified dataset 입력을 tokenize한 뒤 opt-in full-model forward smoke와 ignored local report를 생성·검증한다. Download 뒤 단계는 `--offline`을 강제한다.
- `generate_qwen3_labels.py`: 고정 model/dataset에서 project-authored no-tool label protocol을 authoring하고, 명시적 확인 뒤 MPS/CPU generation을 실행한다. Full run은 같은 process에서 ignored metadata-only report와 tracked digest evidence를 차례로 만들고, 각각 후보를 검증한 뒤 원자 교체한다. Verify는 구조·state·digest를 검사한다. 모든 command는 `--offline`을 강제한다.
- `extract_qwen3_hidden_states.py`: 고정된 neutral/current input에서 base `Qwen3Model`의 마지막 input-token hidden state를 추출한다. Local tensor artifact와 report는 Git에서 제외하고 digest evidence만 추적하며 모든 command는 `--offline`을 강제한다.
- `prepare_probe_split.py`: 고정 single-hop train 900행을 label-blind 방식으로 `train`, 환경 단위 `validation`, `development_smoke` 역할에 사전 배정한다. Tracked metadata manifest를 먼저 검증한 뒤 raw-free 상세 index를 ignored `data/processed/`에 원자 작성한다.
- `prepare_probe_materialization.py`: 고정 900행·45 shard에 적용할 15-environment label/feature protocol을 tokenizer로 authoring·검증한다. Prompt/token array/answer와 행별 metadata를 저장하지 않고 aggregate count/hash만 고정하며, model generation과 hidden extraction은 수행하지 않는다.
- `materialize_probe_dataset.py`: 고정 contract로 preflight, 45개 label/feature shard, compaction, readiness를 실행·재개·검증한다. Detailed artifact는 local/ignored이고 raw-free digest evidence만 추적한다.
- `prepare_probe_training.py`: 완료된 readiness와 두 개의 분리된 dependency lock을 검증하고, 실제 fit이나 metric 계산 없이 첫 linear-probe의 전처리·candidate·selection·중단 규칙을 사전등록한다. 모든 command는 `--offline`을 강제한다.
- `train_probe.py`: 격리된 probe 환경에서 고정 입력·계약·runtime을 다시 검증하고, 확인된 한 번의 train transaction 또는 no-fit verify/replay만 수행한다. 첫 fit 전 durable marker, 실패 후 no-auto-retry, JSON+Safetensors bundle의 directory 단위 atomic publish와 raw-free tracked evidence를 강제한다. Root Phase 1-G strict verify는 별도 선행 명령이며 이 CLI가 subprocess로 대신 실행하지 않는다.
- `record_probe_training_failure.py`: v1 최초 production attempt 뒤 보존된 candidate marker와 미생성 산출물 상태를 stdlib-only로 확인해 raw-free tracked failure evidence를 author·verify한다. Fit·prediction·metric을 import하거나 호출하지 않고 marker를 수정하지 않는다.
- `prepare_probe_warning_diagnostic.py`: v1을 재시도하지 않고 같은 numerical path의 첫 warning 위치만 별도 namespace에서 한 번 포착하기 위한 failure-informed diagnostic 계약을 author·verify한다. Contract 단계는 feature tensor를 읽거나 fit·prediction·metric을 실행하지 않는다.
- `run_probe_warning_diagnostic.py`: 동결한 warning diagnostic 계약·runtime·입력과 보존된 v1 실패 상태를 다시 검증한 뒤, 별도 namespace의 fixed 14-operation path를 최대 한 번 실행한다. 첫 warning에서 exact bounded metadata만 남기고 즉시 종료하며 project metric·selection·candidate 1~5·official test는 실행하지 않는다. Durable marker 이후 crash/orphan은 자동 재시도하지 않고, terminal report와 raw-free tracked evidence만 no-clobber 방식으로 게시한다.
- `prepare_probe_training_v2.py`: 보존된 v1/H-D evidence와 두 probe lock의 exact dependency diff를 확인하고 NumPy `2.2.6 → 2.3.1`만 허용하는 failure-informed, validation-metric-blind `linear_probe_v2` 계약을 author·verify한다. V1의 split·representation·scaler·solver·C grid·selection·warning-fatal·no-refit/no-test 규칙을 그대로 고정하고, 계약 commit 뒤 `identity(15) @ identity(15)` durable one-shot preflight를 먼저 통과해야 v2 training을 최대 한 번 허용하도록 사전등록한다. 이 script는 실제 preflight, fit, prediction, project metric, selection, refit, official test를 실행하지 않는다.
- `train_probe_v2.py`: 사전등록 commit과 별도 NumPy 2.3.1 환경·고정 input·runtime을 재검증하고, durable identity preflight와 production training을 서로 다른 one-shot transaction으로 실행·검증한다. Preflight evidence가 별도 Git commit으로 고정되기 전에는 training marker를 만들지 않으며, candidate/orphan·warning·source drift는 자동 재시도하지 않는다. Structural verify와 saved-parameter strict replay를 분리하고 fixed path 외 인자를 허용하지 않는다.
- `prepare_probe_official_test.py`: 선택된 v2 train-only checkpoint를 수정 없이 평가할 official-test materialization·null·metric·subgroup·threshold·one-shot access 규칙을 standard-library-only로 author·verify한다. Dataset card의 test metadata와 frozen baseline hash만 읽으며, official test row download/read, fit, prediction, metric, network를 실행하지 않는다.
- `materialize_probe_official_test.py`: 사전등록 commit·runner source·Git ancestry를 다시 검증하고 고정 When2Tool revision의 `single_hop/test` source campaign, 15-environment preflight, label/feature shard, compaction/readiness를 각각 durable one-shot 단계로 실행·검증한다. `index-source`만 network를 허용하고 이후 단계는 offline이며, fixed path 외 입력과 자동 retry를 허용하지 않는다.
- `evaluate_probe_official_test.py`: strict readiness 뒤 선택된 v2 train-only checkpoint의 저장 scaler·candidate 4만 사용해 threshold `0.5`의 terminal official-test 평가를 최대 한 번 수행한다. Fit·partial-fit·refit·threshold search를 금지하고 structural `verify`와 saved-parameter `strict-replay`를 분리한다.
- `record_official_test_source_failure.py`: 첫 `index-source` attempt의 durable marker, runner Git/hash, source index·success manifest·downstream output 부재를 standard-library-only로 검증하고 raw-free failure evidence를 author·verify한다. Network, row read, Qwen preflight, fit·prediction·metric을 실행하지 않으며 marker를 수정하지 않는다.
