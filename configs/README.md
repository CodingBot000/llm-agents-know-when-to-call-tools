# Configs

모델, probe 학습, 평가 조건을 재현 가능한 설정 파일로 관리할 위치다.

`models/`에는 고정 model/dataset manifest를 연결하는 tokenizer와 forward smoke 계약을 둔다. `labels/`에는 model-adaptive no-tool label의 prompt·generation·parser·판정 계약을 둔다. `features/`에는 label prompt와 분리된 neutral/current hidden-state 입력·layer·token 위치·저장 계약을 둔다. `materialization/`에는 15개 환경·900행 전체를 45개 shard로 만드는 독립 label/feature 계약, preflight 선택, null/readiness 정책을 둔다. `probes/`에는 completed readiness에서 출발하는 train-only 전처리·candidate fit·validation selection·test 봉인 계약을 둔다. `baselines/`에는 probe를 사용하지 않는 native tool-choice 같은 비교 정책을 결과 관찰 전에 고정한다. `thresholds/`에는 이미 선택된 probe의 threshold grid·trade-off metric·no-selection 경계를 sweep 전에 고정한다. `ablations/`에는 동결 baseline에서 representation 같은 한 요소만 바꾸는 비교와 no-winner 경계를 수치 전에 고정한다. `workflows/`에는 frozen decision을 LangGraph state·transition·fallback과 연결할 orchestration replay 규칙을 graph 실행 전에 고정한다. `multistep/`에는 별도 `multi_hop` source와 3-step state 전이·failure propagation 평가를 실행 전에 고정한다. `external_validation/`에는 원 논문 밖 benchmark의 source·population·평가 경계를 performance 관찰 전에 고정한다. `analysis/`에는 결과를 이미 본 exploratory 작업도 입력·고정식·출력·금지된 해석을 실행 전에 고정한다. Upstream prompt 원문, token ID 배열, logits와 decoded output은 저장하지 않는다. 마지막 boundary token ID 한 개는 위치 계약 검증용 scalar로만 기록한다.

Probe 계약은 실행 전에 근거와 함께 고정한다. 아직 계산하지 않은 metric이나 선택 결과를 placeholder로 채우지 않는다.
