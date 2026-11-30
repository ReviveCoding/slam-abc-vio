# OpenVINS와 G9의 EuRoC 비교

이 어댑터는 원시 스테레오 영상과 IMU를 OpenVINS에 넣는다. `trajectory`는 OpenVINS의 발행 상태를 기록한다. `seed`는 첫 발행 때의 IMU 자세·위치·속도·바이어스·중력과 21차원 공분산을 G9 공통 후단에 넘긴다. 양쪽 모두 요청의 마지막 카메라 시각에 발행된 상태만 받아들인다. 실행 시점 이전에 취득된 양안 영상이 없는 카메라 시각에는 IMU만 누적한다.

검증한 OpenVINS 커밋은 `69488123ed9362dd44b6f28e7f4680abbff1442b`다. EuRoC 공식 설정에서 동적 초기화를 켜고 카메라 보정을 고정한다. 공식 초기화기가 정지 후 움직임을 감지하면 정적 초기화 경로도 사용할 수 있다. 빌드 단계에서 개발 9비행의 실제 사이드카와 카메라 내부·외부 보정, IMU 잡음과 주파수를 대조한다. [OpenVINS 소스](https://github.com/rpng/open_vins/tree/69488123ed9362dd44b6f28e7f4680abbff1442b) · [공식 설치 안내](https://docs.openvins.com/gs-installing.html)

G9 루트에서 다음 명령으로 ROS 없이 빌드한 OpenVINS 공유 라이브러리에 연결하고 합성 입력을 점검할 수 있다. `OUTPUT`에는 새 경로를 사용한다. 빌드 영수증에 컴파일 인자와 런타임 라이브러리, 소스와 실행 파일 지문이 기록된다.

```sh
G9_PY=python
EXT="$PWD/runs/integrated-remaining-v1/external"
OUTPUT="$EXT/reproduction-build"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$G9_PY" -B -m development.openvins_adapter.build --open-vins "$EXT/open_vins" \
    --library "$EXT/build/libov_msckf_lib.so" --prefix "$EXT/sysroot/usr" --output "$OUTPUT"
"$G9_PY" -B -m development.openvins_adapter.check "$OUTPUT" "$OUTPUT/technical-receipt.json"
```

합성 점검은 두 카메라 보정으로 같은 3D 점을 투영한다. 2프레임에서는 미발행을, 움직임을 포함한 86프레임에서는 두 모드의 동일 시각 자세·위치·속도와 초기 공분산을 확인한다. 파일 인터페이스의 비용에는 매 카메라 시각까지 누적된 입력의 재처리, 파일 입출력과 프로세스 시작 시간이 포함된다. 온라인 스트리밍 배포의 처리 시간에는 별도 측정이 필요하다.
