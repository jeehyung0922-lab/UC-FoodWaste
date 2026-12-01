# SF-MM-M01 · Early Fusion 센서 제거 분석

**상태** RTX 5090 M01 센서 제거 Export 및 로컬 공통 평가 완료. 결과는 seed 42의 잠정 Validation 결과다.

## 평가 설계

19채널로 학습한 M01 Epoch 20 체크포인트 하나를 고정한다. 기존 로더는 원본 NPZ의 RGB `[2,1,0]`, MSI `3:18`, Thermal `18`을 꺼내고, Train-only 통계로 정규화한 뒤 RGB → MSI → Thermal 순으로 결합한다. M01의 개입 지점은 **정규화 후, 첫 19채널 Conv2D 직전**이다. M02는 센서 분기의 **출력 특징**을 Fusion 전에 제거한다.

| Mode | 정규화 후 M01에서 0으로 대체하는 채널 |
|---|---|
| full | 모두 유지 |
| no_msi | 3–17 |
| no_thermal | 18 |
| rgb_only | 3–18 |

입력은 모든 모드에서 B×19×512×768이다. Batch 2, FP32, eval 및 inference mode를 유지한다. 센서가 누락된 상태로 학습한 적이 없으므로 결과는 각 개입에 대한 조건부 민감도로 해석한다. 센서별 순수 기여를 더하거나, 독립 학습 모델 및 실제 고장 상태의 성능으로 일반화하지 않는다.

M01의 고정 Threshold는 0.087, M02의 고정 Threshold는 0.185다. 두 표는 각 모델의 운영점에서 발생한 변화를 보여준다. 모델·모드 간 동일 FPR 제약 비교에는 재선정 결과를 쓴다. RGB 전용으로 학습한 T02 Epoch 20은 참고 기준이다. 전체 231/242, 소형 32/42, 초소형 6/12, AUsPRO 0.915726이었다. M01·M02의 `rgb_only`는 19채널로 학습한 모델에서 추론 시 센서를 제거한 조건이다. 모든 수치는 고정 Validation 84장과 Polygon 242개 기준의 잠정 비교다.

## RTX 5090 서버 검증 및 Export

저장소 루트에서 기존 default CUDA 환경으로 실행한다. 기존 M01 Epoch 20 확률맵과 메타데이터가 서버에 있어야 한다. 실행은 새 출력 경로에서 진행한다.

```powershell
$py = 'C:\Users\pepslab\venvs\user4\default\Scripts\python.exe'
$seg = 'runs/segformer'
$run = "$seg/SF-MM-M01"
$out = "$run/modality_ablation/epoch_020"
$code = 'SegFormer/research/early_fusion_ablation.py'
$shared = @(
    '--run', $run,
    '--npz-dir', 'data/multimodal/images',
    '--split', 'SegFormer/data_split.csv',
    '--masks', 'data/data_processed/masks',
    '--normalization', "$seg/mm_m01_train_normalization.json",
    '--reference', "$run/evaluation/epoch_020/probabilities",
    '--device', 'cuda'
)
& $py -B $code verify @shared
if ($LASTEXITCODE -ne 0) { throw 'M01 ablation preflight failed' }
& $py -B $code export @shared --out $out
if ($LASTEXITCODE -ne 0) { throw 'M01 ablation export failed' }
```

검증은 M01 기록의 Validation NPZ/GT 합산 지문, Epoch 20 체크포인트와 정규화, 기존 모델 로더를 대조한다. 첫 실제 Validation 배치에서 Full → 센서 제거 → Full, 입력·모델 상태 불변, 정확한 0 및 활성 채널 보존을 확인한다. Export는 새 Full 확률맵 84장을 원본 Full과 SHA-256으로 비교한 뒤 네 모드를 확정한다. 불일치 시 `epoch_020_full_mismatches.json`에 이미지별 dtype·shape, 서로 다른 픽셀 수와 최대 절대차를 기록하고 종료한다. 허용오차는 적용하지 않는다. Shape와 dtype이 같고 다른 픽셀이 0이면 먼저 NPY 파일 헤더를 확인한다. 픽셀이 다르면 기존 Export 환경, FP32 연산 설정 및 순서를 대조한다.

## 로컬 공통 평가 및 비교

서버의 새 `modality_ablation/epoch_020/`을 로컬 M01의 같은 상대 경로에 복사한다. 아래 명령은 기존 M01 Full 평가와 동일한 자산·프로토콜·확률맵 SHA 및 Threshold 0.087을 검증한다. M02는 기존 평가와 확률맵을 재사용한다.

```powershell
$py = '.venv/Scripts/python.exe'
$seg = 'runs/segformer'
& $py -B SegFormer/research/compare_modality_ablation.py `
  --m01 "$seg/SF-MM-M01/modality_ablation/epoch_020" `
  --m02-maps "$seg/SF-MM-M02/modality_ablation/epoch_020" `
  --m02-eval "$seg/sssa_comparison/ablation" `
  --reference-eval "$seg/multimodal_comparison/evaluations/epoch_020" `
  --assets 'runs/common_evaluation/validation_assets' `
  --npz-dir 'data/multimodal/images' `
  --out "$seg/modality_comparison"
```

비교 폴더에는 별도 고정·재선정 Threshold 표와 그래프, Full 대비 차이, 다섯 방향의 Region ID 변화, 크기·재질·그룹별 변화, FPR–Recall 곡선 및 대표 RGB Overlay를 산출한다. 고정 Threshold에서 FPR 2% 초과도 원값을 보고한다. 결과는 단일 seed 42 조건으로 해석한다.
## 검증 결과

M01과 M02 각각 Epoch 20 체크포인트·config·입력 명세 SHA-256을 실제 파일과 대조했다. 양쪽 네 모드에서 모델당 336개 확률맵의 ID와 평가 Manifest 해시를 확인했다. M01의 Full 확률맵은 기존 Full과 84/84 파일의 SHA-256이 일치했다. 두 아키텍처의 Validation NPZ 지문·밴드 순서, 공통 Split·GT·Polygon 자산, 평가기 소스와 프로토콜도 일치했다. M01의 정규화 Manifest와 Validation NPZ·GT 합산 지문을 Run 기록과 대조했다. 비교 분모는 전체 242, 소형 42, 초소형 12 Polygon이다.

## Fixed Threshold

M01은 0.087, M02는 0.185를 각자의 네 모드에 고정했다.

| 모드 | M01 전체 / 소형 / 초소형 | M01 FPR | M02 전체 / 소형 / 초소형 | M02 FPR |
|---|---:|---:|---:|---:|
| Full | 233 / 33 / 6 | 1.9947% | 230 / 32 / 7 | 1.9988% |
| No MSI | 216 / 20 / 4 | 1.6242% | 182 / 16 / 4 | **2.0389%** |
| No Thermal | 232 / 32 / 6 | **2.0246%** | 212 / 30 / 6 | **2.0817%** |
| RGB-only | 209 / 20 / 4 | 1.5303% | 97 / 16 / 4 | **4.4532%** |

MSI 제거 시 M01의 FP는 102,816px 감소하고 FN은 429,136px 증가했다. M02는 FP가 11,136px, FN이 847,789px 증가했다. RGB-only에서 M01의 FP는 128,870px 감소하고 M02의 FP는 680,995px 증가했다. 고정 운영점의 FP 방향도 두 아키텍처에서 달랐다.

## FPR-controlled

| 모델·모드 | Threshold | 전체 / 소형 / 초소형 | AUsPRO | IoU | Pixel Recall | Precision | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| M01 Full | 0.087 | 233 / 33 / 6 | 0.922995 | 87.28% | 96.42% | 90.20% | 1.9947% |
| M01 No MSI | 0.048 | 218 / 22 / 4 | 0.844139 | 81.60% | 90.15% | 89.58% | 1.9962% |
| M01 No Thermal | 0.091 | 232 / 32 / 6 | 0.916389 | 86.82% | 95.91% | 90.15% | 1.9957% |
| M01 RGB-only | 0.043 | 211 / 22 / 4 | 0.824062 | 80.21% | 88.59% | 89.44% | 1.9913% |
| M02 Full | 0.185 | 230 / 32 / 7 | 0.911359 | 85.72% | 94.71% | 90.03% | 1.9988% |
| M02 No MSI | 0.193 | 182 / 16 / 4 | 0.691890 | 71.00% | 78.44% | 88.22% | 1.9959% |
| M02 No Thermal | 0.201 | 211 / 30 / 6 | 0.820538 | 64.39% | 71.13% | 87.16% | 1.9955% |
| M02 RGB-only | 0.714 | 65 / 7 / 1 | 0.186940 | 21.16% | 23.38% | 69.01% | 1.9997% |

| 비교 방향 | M01 전체 / 소형 / 초소형 탐지 변화 | M02 전체 / 소형 / 초소형 탐지 변화 |
|---|---:|---:|
| Full → No MSI | −15 / −11 / −2 | −48 / −16 / −3 |
| Full → No Thermal | −1 / −1 / 0 | −19 / −2 / −1 |
| Full → RGB-only | −22 / −11 / −2 | −165 / −25 / −6 |
| No Thermal → RGB-only | −21 / −10 / −2 | −146 / −23 / −5 |
| No MSI → RGB-only | −7 / 0 / 0 | −117 / −9 / −3 |

- **MSI 제거**에서는 M02의 전체 Recall 하락이 19.83%p로 M01의 6.20%p보다 컸다. 소형은 M01 33→22, M02 32→16이었다. 초소형은 모두 4개를 탐지했으며 Full 대비 M01은 2개, M02는 3개 줄었다. 유리 탐지는 M01 11개, M02 39개 감소했다.
- **Thermal 제거**에서는 M02의 전체 Recall 하락이 7.85%p로 M01의 0.41%p보다 컸다. 순변화에는 교체가 포함된다. M01에서 신규 탐지 1개·신규 미탐 2개, M02에서 신규 탐지 4개·신규 미탐 23개였다. M02에서는 Thermal 제거가 MSI 제거보다 Pixel Recall을 더 크게 낮췄다.
- **RGB-only**의 전체 탐지는 M01 211/242(87.19%), M02 65/242(26.86%)였다. 각 Full 탐지 개수 대비 유지율은 90.56%와 28.26%다. 소형/초소형 유지율은 M01 66.67%/66.67%, M02 21.88%/14.29%였다. 두 RGB-only 모드에서 Full 대비 신규 탐지가 0개여서 이 비교에서는 탐지 개수 비율이 기존 Region ID 유지율과 일치한다. RGB 전용으로 학습한 T02는 231/242, 소형 32/42, 초소형 6/12, AUsPRO 0.915726이었다.
- **오탐과 미탐**은 FPR 제약을 적용한 뒤에도 분포가 달랐다. RGB-only의 Group B FPR은 M01 0.1295%, M02 1.4999%였다. Full 대비 RGB-only FN은 각각 413,691px, 3,769,939px 증가했다. 일부 그룹의 FPR이 2%를 초과할 수 있으며 상한은 전체 배경 픽셀에 적용했다.

이번 조건에서 M02가 두 센서 제거와 동시 제거 모두에 더 민감했다. M01은 정규화 후 입력을 0으로 만들고 M02는 분기 출력을 0으로 만들므로 이 차이는 두 체크포인트와 각 개입에 한정된다. 두 모델은 센서 누락을 학습하지 않았으며 센서별 효과를 합산하지 않는다.

`runs/segformer/modality_comparison/`에 두 방식의 전체 CSV와 `comparison.json`, 탐지 유지율·재질·FPR–Recall 그래프, 대표 RGB Overlay 4개를 저장했다. `*_region_pairs.csv`에서 동일 Region ID의 변화를 조회할 수 있다.
