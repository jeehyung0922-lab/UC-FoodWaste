# S-SSA Seed 44

S-SSA Seed 44의 동결 Threshold는 **0.012**이다. 마지막 Epoch Train/Validation Loss는
0.1746/1.6000이며, 가장 낮은 Validation Loss는 Epoch 27의
0.1634였다. 확정된 최종 Epoch와 Threshold를 유지했다.

| Split·지표 | Seed 44 | 다른 9개 평균 | 다른 9개 범위 |
| --- | --- | --- | --- |
| validation Small Region Recall | 16.67% | 71.96% | 64.29–83.33% |
| validation Overall Region Recall | 38.84% | 94.44% | 92.98–96.69% |
| validation Tiny Region Recall | 8.33% | 37.04% | 25.00–58.33% |
| validation Pixel Recall | 45.95% | 95.55% | 92.80–96.53% |
| validation Pixel Precision | 81.75% | 90.11% | 89.88–90.19% |
| validation Pixel FPR | 1.95% | 2.00% | 1.99–2.00% |
| test Small Region Recall | 15.38% | 66.67% | 59.62–73.08% |
| test Overall Region Recall | 41.54% | 93.03% | 91.54–93.85% |
| test Tiny Region Recall | 9.52% | 42.86% | 28.57–47.62% |
| test Pixel Recall | 53.43% | 96.74% | 95.84–97.40% |
| test Pixel Precision | 81.63% | 89.76% | 88.70–90.78% |
| test Pixel FPR | 2.38% | 2.19% | 1.93–2.44% |

| Split | 크기 구간 (px) | Seed 44 탐지 / 영역 | 다른 9개 평균 Recall |
| --- | --- | --- | --- |
| validation | 0–<1000 | 1/12 | 37.04% |
| validation | 1000–<5000 | 6/30 | 85.93% |
| validation | 5000–<10000 | 11/38 | 98.54% |
| validation | 10000–<25000 | 51/109 | 98.98% |
| validation | 25000–<∞ | 25/53 | 100.00% |
| test | 0–<1000 | 2/21 | 42.86% |
| test | 1000–<5000 | 6/31 | 82.80% |
| test | 5000–<10000 | 10/43 | 98.97% |
| test | 10000–<25000 | 59/113 | 99.71% |
| test | 25000–<∞ | 31/52 | 100.00% |

Seed 44는 전체 주 분석에 포함했다. 위 표는 다른 9개 Seed와의 기술적 대조다. 학습 곡선과 운영 지표만으로 급락의 원인을 특정할 수 없다.
