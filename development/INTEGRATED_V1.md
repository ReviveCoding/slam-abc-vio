# G9 통합 실험 설계 v1.0 실행 안내

운용 기본값은 E7이다. 첫 개발 비교는 **명시적 재시작 7비행 × E7 및 고정 depth_consensus**이며 모두 원 카메라 시계의 20초에서 시작해 40초를 관찰한다. 계획 파일은 [first14-plan.json](first14-plan.json)이다. 비행 순서는 MH_01_easy, MH_03_medium, MH_04_difficult, V1_01_easy, V1_02_medium, V2_01_easy, V2_02_medium이다. 요청 ID에는 단계, 비행, 창 번호, 조건이 들어간다.

## 계획과 첫 실행

저장소 루트에서 다음 명령은 등록 원장의 메타데이터로 계획을 표준 출력에 쓴다. `--output` 파일을 주면 배타적으로 생성한다.

```sh
python -B -m development.integrated
```

다음 명령은 첫 14건을 재생한다. [비행별 결과](../evidence/restart-seven-flights.csv)에서 기존 측정값을 확인할 수 있다. 출력 디렉터리의 부모 `runs`가 존재해야 한다.

```sh
python -B -m development.integrated --mode run --study B --backend frozen --output runs/integrated-v1-b-first14
```

실행 모드는 요청을 먼저 선언하고 요청마다 단일 스레드 CPU 워커를 띄운다. 실제 센서 파일 및 보정 메타데이터의 지문은 해당 워커가 확인한다. 일치하는 초기화도 각자 실행하므로 계산 비용을 공유하지 않는다. `requested.json`, `status/`, `cases/<id>/input.json`, `run.json`, `trajectory.npz`, `scores.json`을 대조할 수 있다. 후속 실행 경로가 이미 존재하면 전체 요청을 거절한다. 중단된 배치의 분모는 `python -B -m development.launch summary OUTPUT`으로 읽는다.

## 요구사항과 실행 전 증거

| 설계 | 실행 선택과 코드 | 합성 또는 메타데이터 증거 |
|---|---|---|
| 4, 5.1, 8 A·B | `A`는 기존 원장·소유 궤적·공통 쌍·서비스 시간·독립 검증 메타데이터를 대조한다. `B`는 `restart_pilot.initializer`, `PriorityStart`, `motion.MotionStart`, `runner.replay_one`을 사용한다. `diagnostics`는 과거 E8·깊이 전용·4° 검사를 분리한다. | `test_pilot_metadata_only`, `test_plan_is_metadata_only_and_cli_args`, `test_causal_cut_and_frozen_equivalence`, `test_fresh_time_and_one_additional_interval`, `test_pure_rotation_left_only_and_expiry` |
| 5.2, 8 C | `C`의 캐시/원영상 확장 × 기본/공분산 보정. `integrated_geometry`가 과거 삼각측량, 양방향 LK, 왜곡 보정, ID·공간 중복 제거와 몸체 자세를 처리한다. `C-controls`는 후보 한도·표본열, 방위 단독/깊이 불확실성, 기존 가설/전체 재추정, 유지 문턱, 호출 재배정·CPU 예산을 비교한다. `time-pairs.json`에는 실제 발행 뒤에도 동일 격자의 진단이 남는다. | `test_geometry_and_partial_stereo`, `test_raw_roundtrip_and_no_future_decode`, `test_detection_rearm_budget_reassignment_and_bounds`. `component_comparison`은 정확한 양끝 ns로 기존 손실·추가 성공·편입·상호작용을 구한다. |
| 5.2 회고 상한 | `upper`는 짧은 등록창의 캐시/선택/보류 분기를 같은 필터로 재생한다. `best_path`는 동결 E7 우선권, 연속열, 새 구간 검증과 예산을 각 경로에서 유지한다. 시간 단축은 같은 요청의 기준 지속 품질 시각과 비교한다. | `test_detection_rearm_budget_reassignment_and_bounds`. 탐색 한도의 남은 경로 수, 참조 지원, 관측 최선과 완전 탐색을 함께 기록한다. |
| 5.3–5.4, 8 D | `D`, `labels`, `fit`, `select`. `ResearchRecovery`는 과거 IMU로 회전을 제거한 흐름·시차·분포·정보 약축·잔차 지속성·중복·새 영역을 계산한다. 시간/링크/RMS/기하/확률 점수, 시간·무작위·트랙/공간 분리와 추가 대기를 비교한다. `integrated_studies`는 미발행 제안도 당시 상태로 고정해 2초간 동결 후단으로 평가한다. | `test_fresh_time_and_one_additional_interval`, `test_coincident_e7_during_extra_wait`, `test_pure_rotation_left_only_and_expiry`. 참조 부족은 null이다. 예측 섭동 폭과 실제 포함 여부는 `empirical_spread_coverage`에 기록한다. |
| 5.5, 8 E | `E`는 정상 E7과 자연 자동 전환을 전체 비행에서 비교한다. `E-injection`은 명시한 트랙/우영상/카메라 공백 또는 IMU 시계 교란을 별도 실행한다. `LossDetector`, `Allocation`, `align_recovery`가 상실·만료·재무장·복귀와 발행 시각을 처리한다. | `test_closed_loop_loss_and_reacquisition`, `test_detection_rearm_budget_reassignment_and_bounds`. 지상 진실을 사용하는 상실·오발동 집계는 저장된 궤적의 사후 분석이다. |
| 6, 8 F | `F-reset`, `F-gravity`, `F-vision`, `F-noise`, `F-cross`. `integrated_filter`가 동결 정책과 `filter_runtime`을 연결한다. 원래 리셋, 21×21 보존·지도 정리/유지, 최초 200개 IMU 중력, 고정/자동 ZUPT 및 적용/보류 분기, 동일 감쇠량 무작위 방향 대조를 실행한다. 품질 가중치와 게이트는 개별 인자이며 기존 전역 상수 및 V1_01 모델을 사용한다. | `test_backend_factorial_uses_numerical_paths`, `test_prior_noise_packet_keeps_accepted_and_rejected`, 기존 `test_whitening_matches_explicit_projected_covariance`, `test_covariance_saved_for_actual_reset`. 고정 일정은 같은 시각 그리드와 초기 필터 상태를 검증한다. |
| 7, 8 G | `integrated_statistics`, `integrated_diagnostics`, `score`가 B, U, B+U, 네 서비스 시간, 공백, 지속 품질과 절단 대기, 공통 1/5/10/20초 위치·회전 RPE 및 지지 시간, 카메라 기준 3/5/10초 정렬, Leica 10초 위치를 계산한다. `G`는 등록된 신규 비행과 봉인된 소스·계획을 사용한다. | `test_no_reference_and_lost_anchor`, `test_exact_gap_and_reference_only_leica_clock`, `test_new_and_historical_decisions`. 누락·기각·중단·시간 초과는 최초 요청 원장에 남는다. |
| 8 G 외부 비교, 9 | `OpenVINS`, `integrated_external.external/convert`. 동일 센서 창의 양안 영상과 IMU를 내보내고 EXE/보정/원영상 해시를 확인한다. 전체 상태 또는 초기 상태를 SI 단위, 정수 ns, 몸체 좌표와 공분산으로 전달한다. | `test_external_exchange_uses_only_synthetic_stereo`. 프로그램 호출 자리에 합성 응답을 주입해 입력 격리, 좌표 및 시계 계약을 확인했다. 실 OpenVINS 실행 성공은 미확인이다. |
| 9 원장 | `launch.run_batch/summarize`, `integrated_runtime.run_case/execute`, `verify_integrated`. 기존 실행기의 역할 기본값은 development다. 봉인 신규 확인에서만 confirmation을 받는다. | `test_numerical_filter_and_offline_score_through_batch`는 임시 출력에 실제 MSCKF와 채점기를 연결하고 재시도의 중복 출력을 검사한다. 기존 `test_pass2`·`test_safety`의 분모·원자적 발행 검사를 포함한다. |

## 후속 자원과 판정

`--resources FILE`은 JSON 객체다. 기본 B 계획에는 필요하지 않다. 아래 파일·경로와 체크섬은 실제 실행 전에 실험 담당자가 등록한다.

- 원영상이 필요한 비행은 `assets[sequence].raw = {"path": "...", "sha256": "..."}`를 제공한다. 해시는 원장의 원본 아카이브 해시와 같아야 한다. CPU 대조에는 같은 장비와 스레드 수를 쓰고 실제 호출 수, 처리 CPU 시간, 예산 초과분을 비교한다. 자동 배분의 개발 기본 CPU 한도는 비행당 100 ms이며 `cpu_budget_ms`로 사전 지정할 수 있다. 자동 복귀마다 예산을 새로 부여하지 않는다. `budget_tolerance_ms`는 실사용 CPU 차이의 허용량이며 기본값은 0이다. 표적 배분의 단독 기여는 실제 호출 수와 CPU가 사전 허용량 안에서 일치할 때 평가한다. 센서 시계와 단일 워커의 측정 처리시간으로 재구성한 발행 가능 시각은 별도로 기록한다.
- `labels`가 저장한 `labels.json`과 `residuals.json`을 `fit`의 `label_files`, `residual_files`에 경로·SHA-256 쌍으로 제공한다. 개발 적합은 V1_01/V1_03/V2_03/MH_01, 확률·문턱 보정은 V1_02/MH_03, 선택은 V2_01/V2_02/MH_04다. `model_file`에 산출된 `fit.json`의 경로·해시를 등록한다. 경과 시간·연속열·기하·적합 오차 문턱도 같은 두 보정 비행에서 정한다. 근거가 모자라면 해당 조건의 발행을 보류한다. 품질 모델 학습에 쓰인 V1_01은 그 모델의 외부 효과 집계에서 제외된다.
- `allocate`는 `scorecards`와 `donor_condition`을 받아 같은 실패 이유·깊이 수 구간 안에서 행동 횟수를 보존한 순열을 만든다. 결과를 `allocation_file`로 지정한다. 비행별 호출 상한은 `call_budget`, 회고 탐색 한도와 창은 `max_paths`와 `window_s`다. 완전 탐색 여부 및 실제 사용량을 비교표와 함께 읽는다.
- `select`에 개발 `scores.json`을 `scorecards` 경로·해시 쌍으로 공급한다. `F-cross`에는 검토가 끝난 `selected_initialization`과 `selected_backend`가 필요하다. `oracle_scores`는 평가 전용 회고 상한 결과, `superiority_family`는 사전 정의한 추가 우월성 비교 이름, `planning_missing_probability`는 신규 표본 모의계획용 참조 결측률이다.
- `new_flights`의 각 항목에는 고유 비행 이름, 장면 `scene`, `planned_flights`, 캐시 `local_cache_candidate`, `metadata_sha256`, `recorded_cache_sha256`, `recorded_archive_sha256`, `windows`의 시작·길이·모드, `reference`의 경로·해시를 제공한다. 참조 NPZ는 `camera_ns`, `body_position_m`, `body_q_xyzw`, `valid`를 사용한다. 선택적 `leica` 파일은 `ns`, `position_m`, `lever_body_m`를 담는다. `confirmation.once_marker` 경로를 계획에 먼저 포함하고, `confirmation.plan_sha256`과 `confirmation.source_sha256`을 누락 없이 봉인해야 한다. 이동 재시작 창은 40초이고 정상 및 자동 모드는 시작 0, 길이 `null`인 전체 비행이다. 자동 확인에는 개발에서 선정한 `selected_automatic`을 등록한다. 모든 계획 비행을 등록한 뒤 실행할 수 있다. 신규 비행의 OpenVINS 비교와 이동 재시작 상한은 각각 별도 계획과 일회성 표식을 사용한다. 확보한 신규 비행은 현재 0개다.
- 외부 자원 `openvins.executable`, `openvins.calibration`은 경로·해시 쌍이며 `T_sensor_body`는 몸체에서 출력 센서로 가는 4×4 변환이다. 기본 브리지는 요청 JSON 경로 한 개를 받아 `openvins.json`에 `protocol=1`, `frame=world_from_sensor`, `mode=trajectory|seed`, 상태 행들을 쓴다. `native` 인터페이스는 등록한 `argv`의 `{dataset}`, `{calibration}`, `{output}`, `{seed}`를 대입해 셸 없이 실행한다. 시간창으로 자른 EuRoC 디렉터리와 헤더 있는 상태 CSV가 계약이다. 위치·속도·각속도·xyzw·공분산의 필드 및 초기 상태의 오차 순서는 [변환기](integrated_external.py)에 정의돼 있다. 배포본의 명령 형식과 내보내기 형식은 현장 검증 대상이다.

외부 보정과 G9 입력의 연결에는 `openvins.calibration_sidecar_sha256`이 필요하다. 여러 비행에서 보정 파일 또는 메타데이터 지문이 다르면 `assets[sequence].openvins`에 비행별 설정을 둔다. `labels`의 선택적 `sampling`에는 routine과 difficult 양쪽의 포함 확률을 기록한다. 기본 포함 확률은 모두 1이다.

신규 명시적 재시작의 주 비교는 비행 동일 가중 평균 ΔB ≤ −0.50초, 단측 95% 상한 < 0, 신규 하드 실패 0과 비행별 B/B+U·지속 대기·정확도 한도를 함께 본다. 역사적 E8 전체 교체 판정은 두 보류 비행 각각의 한도와 적어도 한 비행의 사전 정의 이득을 사용했다. MH_02_easy·MH_05_difficult는 역사적 확인으로 격리한다. 3비행·15개 요청·5개 고유 궤적의 기존 파일럿은 회귀 근거다. 새로운 비행 단위 증거는 이후 실행으로만 생긴다.

OpenVINS 파일 인터페이스는 각 카메라 시점까지의 영상·IMU만 내보낸다. 궤적 모드에서는 해당 시점에 반환된 상태를 기록하고, 초기 상태 교환은 첫 발행에서 외부 호출을 마친다. `prefix_calls`, 읽은 영상 바이트, 자식 프로세스 CPU와 요청별 대기열에 접두 구간 재실행 비용이 포함된다. 실제 스트리밍 배포의 지연은 별도로 측정해야 한다.

동결 필터와 개발용 변형의 합성 검증 사례는 [회귀 검증 설명](verification.md)에 정리했다.

## 허용된 검증 재현

설계에서 수치가 정해지지 않은 항목에는 개발용 초기값을 두었다. 자동 감지는 마지막 유효 스테레오 상대 자세 이후 0.5초와 세 프레임 연속 저하를 요구한다. 복구 후 다섯 프레임의 건강한 트랙 근거로 재무장하며 복구 대기는 5초에서 만료한다. 장애 사건당 단일 추가 검증은 다음 0.30초 안에서 끝내야 한다. 확률 보정에서는 비행 가중 오발행률 5%를 문턱 선택 기준으로 사용한다. 비행 부트스트랩은 독립 비행 8개부터 표시하고 더 적으면 개별 차이와 한 비행씩 제외한 민감도를 남긴다. 이 값들의 실제 운용 적합성은 개발 결과로 검토한다.

아래 `PY`는 안내용 셸 변수다. `verify_integrated synthetic`은 명시적으로 허용한 합성 테스트만 실행하며, 임시 경로 밖의 센서·궤적 아카이브 읽기를 차단한다. `test_prefix_seed_and_winner_are_causal`은 실제 V2_03 캐시를 열기 때문에 제외한다.

```sh
PY=python
"$PY" -B -m development.verify_integrated static
"$PY" -B -m development.verify_integrated plan
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$PY" -B -m development.verify_integrated synthetic
```

동결 필터는 움직임이 전혀 없는 동일 랜드마크를 장시간 반복한 합성 입력에서 수치적으로 퇴화할 수 있다. 원본은 보존하며, audit 백엔드의 발행 시점 공분산과 실패 원장으로 구분한다. 이 검증에서는 학습·실제 비교·실데이터 재채점·GPU 작업을 수행하지 않는다.
