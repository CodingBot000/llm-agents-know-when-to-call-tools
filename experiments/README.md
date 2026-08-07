# Experiments

baseline, probe, threshold sweep, multi-step, external validation 결과를 보관할 위치다.

아직 연구 성능 실험은 수행하지 않았다. `local/`에는 Git에서 제외되는 machine별 연결성 smoke report만 둔다. 이 report는 model·dataset·protocol hash, device/dtype와 shape·finite 검사 결과를 연결하지만 benchmark나 품질 결과로 해석하지 않는다.

연구 실험을 시작할 때 artifact 보존 정책을 별도로 정하고, 최소한 model·dataset revision, seed, config, timestamp, Git commit을 결과와 연결한다.
