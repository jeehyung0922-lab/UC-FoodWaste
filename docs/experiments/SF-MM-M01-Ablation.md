# SF-MM-M01 · Early Fusion 센서 제거 분석

**상태** 구현 및 로컬 사전 검증. 실제 M01 센서 제거 성능은 RTX 5090 Validation Export 이후 산출한다.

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
