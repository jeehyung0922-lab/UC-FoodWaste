# Phase 10 검증

- 실행 종료 후 백업 인벤토리의 5,977개 상대 경로·파일 크기·SHA-256을 모두 대조했다.
- 원본 CSV에서 Validation 및 Holdout 모델·Seed 조합 각각 30개, 분모 242/42/12 및 260/52/21, confusion 기반 지표를 검증했다.
- 각 Split의 30개 Threshold를 Freeze 및 기존 Run 결과와 대조했다. 60개 결과 JSON의 SHA-256은 기존 보고서 입력 해시와 일치했다.
- 주 지표 대응 검정 6개를 재계산해 기존 t·CI·raw/Holm p·dz·Shapiro·sign-flip과 대조했다. 보조 검정은 각 Split별 24개다.
- CUDA 원시 타이밍 12,000개를 측정 JSON과 대조했다. Batch별 대응 검정 6개, 평균·SD·CI·P95·throughput 등을 재계산하고 저장된 Phase 9 결과로 검산했다.
- Seed 43 패널은 84개 이미지에서 각 모델 confusion 및 지도 해시를 대조하고 선택 Polygon의 overlap과 탐지 여부를 재확인했다.
- PNG 23개를 재개방해 검증했다. 벡터 PDF 23개. 통합 표에서 HPO 81개·비용 결합 60개·대응 검정 54개 행을 확인했다.
- 미확보 사례 범주는 없다.
- 원본 실험 및 데이터 파일은 읽기 전용으로 사용했다. 운영 Threshold 재선정, GPU 추론 및 학습은 수행하지 않았다.

## 코드 회귀 검증

기존 로컬 `.venv`에서 SegFormer 연구 테스트 **22개**, Common Evaluator 회귀 테스트 **14개**가 통과했다. Phase 10은 별도 Python 분석 코드만 추가했으며, Phase 8-B와 Phase 9의 소스, 백업, Git 추적 파일은 변경하지 않았다. 비교용 DeepLabV3+ 공통 평가 원본은 확인하지 못했다. 이미지의 독립적인 카메라 보정 및 공개 권한도 확인하지 않았다.

## 종료 시 재검증

- 공개 경로로 옮긴 분석 코드 6개를 컴파일했다. SegFormer 연구 테스트 22개와 Common Evaluator 테스트 14개를 다시 통과했다.
- 통합 및 정성 분석 네 실행 경로를 별도 출력 위치에서 재현했다. 통합 분석은 보존된 백업의 5,977개 파일을 다시 대조했다.
