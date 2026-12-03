# UC-FoodWaste 최종 연구 통합

Early Fusion은 동결 Holdout의 평균 소형 및 전체 Region Recall이 가장 높았다. 주 지표의 세 사전 지정 대응 검정은 Holm 0.05에서 모두 비유의였다. 추론 측정에서 Early Fusion의 Batch 1 평균은 RGB와 가까웠고, S-SSA는 두 Batch 모두 더 오래 걸렸다.

| 모델 | 소형 Recall | 전체 Recall | IoU | Pixel FPR | FPR >2% |
| --- | --- | --- | --- | --- | --- |
| RGB | 60.58 ± 9.17% | 91.77 ± 1.99% | 84.28 ± 2.27% | 2.09 ± 0.11% | 9/10 |
| Early Fusion | 67.31 ± 4.97% | 93.46 ± 0.99% | 87.25 ± 0.39% | 2.17 ± 0.17% | 9/10 |
| S-SSA | 61.54 ± 16.69% | 87.88 ± 16.30% | 83.18 ± 12.47% | 2.21 ± 0.14% | 9/10 |

| Holdout 주 비교 | 차이 (%p) | 95% CI (%p) | Holm p | Cohen dz |
| --- | --- | --- | --- | --- |
| Early Fusion − RGB | +6.73 | [-0.08, +13.54] | 0.15653 | +0.707 |
| S-SSA − RGB | +0.96 | [-6.06, +7.98] | 0.76380 | +0.098 |
| Early Fusion − S-SSA | +5.77 | [-6.35, +17.88] | 0.61879 | +0.341 |

## 연구의 흐름

1. **Team Baseline Comparison.** Validation 공통 평가에서 YOLO ADE20K 224/242, 팀원 SegFormer RGB 229/242를 탐지했다. 입력 전처리 차이가 있어 구조의 효과 분리는 어렵다. 검증 가능한 DeepLabV3+ 공통 결과를 찾지 못했다. SegFormer RGB 재현을 다음 단계로 정했다.
2. **RGB SegFormer Reproduction.** 원래 RGB 체크포인트의 0.137 운영점과 동일 Region ID 229개를 재현했다. 픽셀 단위 결과에는 차이가 있었다. 재현된 Validation을 대상으로 오류를 조사했다.
3. **Baseline Error Analysis.** 미탐 13개 중 12개가 5,000px 미만이었다. Group B의 image000300은 주석 누락 의심으로 기록됐다. 검수 기록을 GT 수정에 사용하지 않았다. 소형 탐지를 Loss 비교의 우선 지표로 삼았다.
4. **Loss Function Study.** 같은 Seed·20 Epoch의 CE+Dice, Focal+Dice, CE+Tversky, Size-aware CE+Dice에서 소형 탐지는 30·32·31·29/42였다. Focal+Dice를 멀티센서 비교에 사용했다. 단일 Seed 비교다.
5. **Early Fusion.** 같은 Loss·예산에서 RGB T02→19채널 M01은 전체 231→233, 소형 32→33이었다. MSI와 Thermal이 함께 추가됐다. 같은 19채널에서 별도 입력부를 시험할 기준으로 삼았다.
6. **S-SSA Architecture.** 같은 입력·Loss·20 Epoch에서 M01→M02는 전체 233→230, 소형 33→32, 초소형 6→7이었다. 입력 Stem 변경에는 초기화 차이도 포함된다. 다음으로 학습된 센서 의존도를 비교했다.
7. **Sensor Ablation Study.** 공통 FPR 제약에서 RGB-only M01/M02는 211/65개를 탐지했다. M01의 정규화 채널 제거와 M02의 특징 제거는 각각 다른 개입이다. 별도 모델 학습이나 센서 단독 효과로 해석할 수 없다.
8. **Hyperparameter Tuning.** Seed 42에서 각 모델 27개 Validation 후보를 평가해 RGB·Early Fusion H08/E20, S-SSA H07/E30을 선택했다. 같은 Validation을 선택·보고에 사용했으며 H05의 체크포인트 및 확률맵 완전 재현은 확인되지 않았다. 고정 설정을 새 Seed로 반복했다.
9. **Multi-seed Validation.** Seed 43–52, 30회 Run의 작은 Region Recall 평균은 68.33%, 76.90%, 66.43%였다. Early Fusion을 Validation 대표로 동결했다. 대표·Threshold 선정에 사용한 성능이다.
10. **Holdout Test.** 각자의 Validation Threshold를 고정했다. 전체·소형·초소형 분모는 260·52·21이고 모델별 9/10 Seed에서 FPR 2%를 초과했다. 운영점 차이가 그대로 반영된 결과다.
11. **Statistical Analysis.** CSV에서 독립 검산한 사전 지정 검정과 사후 탐색 보조 검정을 분리했다. 아래 목록은 적용한 Holm 보정 범위에서 p<0.05인 결과다. S-SSA Seed 44는 전체 결과에 포함했다.
12. **Inference Benchmark.** RTX 5090 IEEE FP32 Batch 1 평균은 RGB 4.284, Early Fusion 4.282, S-SSA 9.038ms였다. 200회 타이밍을 체크포인트별로 요약한 뒤 Seed를 대응시켰다. 단일 장비 결과이며 카메라 파이프라인 비용은 포함하지 않는다.
13. **Qualitative Analysis.** 고정 Seed 43, 동일 RGB·GT·Polygon과 동결 운영점으로 공통 성공·실패, 모델별 단독 검출, 재질 및 배경 오탐 사례를 구성했다. 미확보 범주: 없음. 패널은 설명용이며 표본 전체의 정량 근거는 집계표에 있다.
14. **Final Contributions and Limitations.** 공통 평가, 센서와 입력부의 단계적 비교, 동결 Holdout, 비용–성능 연결을 하나의 재현 가능한 분석으로 정리했다. 각 단계의 통제 범위와 다중 비교 보정은 별도 문서에 명시했다.

## 보정 후 유의한 지표

- test · Pixel Recall · Early Fusion − RGB · Holm p=0.033514

[분석 방법](experimental_methodology.md) · [전체 통계표](statistical_analysis_report.md) · [Seed 44 분석](sssa_seed44_analysis.md) · [자료 색인](results_index.md)
