# SF-MM-M01 · SegFormer-B0 RGB + MSI + Thermal Early Fusion

**상태** 구현 및 로컬 사전 검증. 실제 초기 상태 확장·SegFormer 모델 Smoke·GPU 학습 성능은 서버 검증 대상이다.

## 목적과 비교 기준

SF-RGB-T02의 Focal + Dice를 유지하고 RGB에 MSI·Thermal을 함께 추가했을 때의 성능 차이를 검증한다. 이 비교는 두 센서의 결합 효과를 다루며 각 센서의 독립 효과는 이후 분리 실험에서 확인한다. Early Fusion을 추후 S-SSA 비교의 기준으로 사용한다.

| 항목 | M01 |
|---|---|
| 입력 | RGB `[2,1,0]` + MSI `3–17` + Thermal `18`, 동일 순서로 결합 |
| 데이터 | NPZ `image`, H512×W768×19, 고정 Train 374 / Validation 84 |
| 모델 및 Loss | SegFormer-B0, Focal gamma 2 + foreground Dice, 별도 Focal alpha 없음 |
| 학습 | 20 Epoch, batch 2, seed 42, AdamW, LR 6e-5, weight decay 0.01, FP16 AMP, augmentation 없음 |
| 공통 평가 | 주 비교 Epoch 20. 보조 후보 5·10·15·17·20. Common Evaluator v0.1과 글로벌 FPR ≤2% 및 기존 Threshold 선정 |
| 주 지표와 보조 지표 | <5,000 px 탐지 수·Recall, <1,000 px 및 전체 Region Recall, AUsPRO, sPRO, IoU, Pixel Recall, Precision, 크기·재질·그룹별 집계 |

기존 갈래의 보조 후보 선정 기준을 사용한다. 소형 탐지 수 → 전체 탐지 수 → AUsPRO → 더 이른 Epoch다. M01 결과는 미측정이다.

## 초기화 및 구현

- `initial_rgb_loss_v1`의 config·safetensors를 T02 `run_config.json`의 해시와 대조한다. T02의 최종 학습 체크포인트를 초기 상태로 쓰지 않는다.
- 첫 projection 커널 `[32,3,7,7]`에 0인 채널 16개를 덧붙여 `[32,19,7,7]`로 확장한다. Bias 및 다른 모든 파라미터·버퍼는 그대로 복사하고 엄격 로딩 전후에 텐서 단위로 대조한다. 원본 `assemble_model`은 분류 Encoder에서 새로운 Decoder를 만들기 때문에, 여기서는 그 채널 확장 원리를 RGB 전체 상태에만 적용한다.
- 원본 `SensorInputs`, `Samples`, `fit_normalization`, `aligned_logits`, `export`를 재사용한다. RGB는 divisor 1 및 ImageNet mean/std 그대로다. MSI와 Thermal의 채널별 평균·표준편차는 Train 374장의 픽셀에서만 기존 함수로 구한다. 분할 해시, 밴드 계약, Train NPZ 해시와 통계를 기록하고 학습에서 검증한다.
- T02의 학습 루프와 Focal + Dice를 그대로 재사용한다. Train·Validation의 NPZ+GT 지문을 T02와 비교한다. 초기 optimizer 상태와 seed·로더 순서는 T02와 같다. 매 Epoch의 Loss, LR, 시간, 체크포인트 SHA-256을 기존 CSV 형식으로 기록한다. 체크포인트 `input_spec.json`은 19채널과 센서별 정규화를 원본 export에 전달한다.

## 승인 후 서버 실행

Windows PowerShell에서 저장소 루트를 기준으로 실행한다. 모델 전용 Python은 기존 default를 사용한다. 경로는 서버의 기존 데이터에 연결한다.

```powershell
$py = 'C:\Users\pepslab\venvs\user4\default\Scripts\python.exe'
$code = 'SegFormer/research/early_fusion.py'
$base = 'runs/segformer/SF-RGB-T02/run_config.json'
$rgb = 'runs/segformer/initial_rgb_loss_v1'
$initial = 'runs/segformer/initial_mm_m01_v1'
$norm = 'runs/segformer/mm_m01_train_normalization.json'
$run = 'runs/segformer/SF-MM-M01'
$split = 'SegFormer/data_split.csv'
$npz = 'data/multimodal/images'
$masks = 'data/data_processed/masks'
& $py -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed' }
& $py $code expand --t02-config $base --rgb-initial $rgb --out $initial
if ($LASTEXITCODE -ne 0) { throw 'Initial state expansion failed' }
& $py $code normalize --split $split --npz-dir $npz --out $norm
if ($LASTEXITCODE -ne 0) { throw 'Train normalization failed' }
& $py $code smoke --device cuda --t02-config $base --rgb-initial $rgb --initial-state $initial
if ($LASTEXITCODE -ne 0) { throw 'M01 Smoke failed' }
```

Smoke는 합성 batch 2의 H512×W768에서 FP32 raw logits 일치와 FP16 AMP backward, 추가 16채널 gradient, GPU 피크 할당 메모리를 확인한다. Optimizer step은 수행하지 않는다. 출력이 유한하고 모든 검증이 통과한 뒤 학습 승인을 받는다.

### RTX 5090 초기 출력 수치 차이 진단

서버 보고에서 raw logits 98,304개 중 13개가 허용오차를 벗어났다. 최대 절대 차이는 `2.63983e-5`, 최대 상대 차이는 `1.52640e-2`였다. 기존 비교는 `rtol=1e-4`, `atol=2e-5`다. 실패가 `assert_close`에서 발생했으므로 당시 코드에서는 그 앞의 전체 상태 텐서 일치 검사를 통과했다. 해당 서버의 체크포인트 파일과 런타임을 로컬에서 다시 읽어 확인하지는 않았다.

```powershell
& $py $code smoke --device cuda --diagnose-fp32 --t02-config $base --rgb-initial $rgb --initial-state $initial
```

진단은 체크포인트 해시와 로딩 상태를 확인하고, RGB 커널·bias·나머지 상태의 정확한 일치 및 추가 16채널의 0을 검증한다. 동일 입력에서 **CUDA 기본 정책**, **CUDA IEEE 설정**, **CPU FP32** 각각의 첫 projection과 전체 raw logits 차이를 출력한다. 모델은 비교 중 eval·FP32이고 autocast는 끈다. 장치 간 차이는 참고치이며 CUDA IEEE 내부 및 CPU 내부 비교에는 기존 허용오차를 적용한다. IEEE 설정은 해당 비교에만 사용하고 FP16 Smoke 전에 복원한다.

기본 정책에서 실패하고 IEEE와 CPU 내부 비교가 통과하면 CUDA 정밀도 정책의 영향을 지지한다. IEEE에서도 projection 차이가 나타나면 입력 채널 수에 따른 CUDA 커널·누산 순서 차이를 추가로 검토한다. CPU에서도 차이가 크거나 텐서 일치 검사가 실패하면 원인을 확인할 때까지 기준을 완화하지 않는다. 출력 오차로 확인된 뒤에만 반복 측정과 Polygon 평가에 영향이 없는지에 근거해 허용오차 조정을 검토한다.

```powershell
& $py $code train --t02-config $base --initial-state $initial --normalization-manifest $norm `
  --split $split --npz-dir $npz --masks $masks --val-masks $masks --out $run
if ($LASTEXITCODE -ne 0) { throw 'M01 training failed' }
$msi = (3..17) -join ','
foreach ($e in @(5,10,15,17,20)) {
    $epoch = 'epoch_{0:000}' -f $e
    $probs = "$run/evaluation/$epoch/probabilities"
    & $py SegFormer/segformer.py export --checkpoint "$run/checkpoints/$epoch" --split $split `
      --npz-dir $npz --msi-bands $msi --thermal-bands 18 --device cuda --batch-size 2 --out $probs
    if ($LASTEXITCODE -ne 0) { throw "Export failed: $epoch" }
}
```

기존 평가기 환경에서 각 `evaluation/epoch_NNN/probabilities/`를 `common_evaluator/main.py evaluate`의 `--maps`로 전달한다. 기존 자산을 `--assets`로 연결하고 평가 출력은 새 `validation/epoch_NNN/`로 지정한다. 채널 수와 모달리티가 통제된 RGB Loss 간 비교용 요약기에 M01을 함께 넘기면 의도된 입력 차이 때문에 거부된다. 비교 시 기존 평가 결과의 Split, GT, Polygon, 프로토콜 해시 및 Region ID를 기준으로 별도 대응한다.

## 검증 범위 및 한계

로컬에서 Train·Validation 458개의 NPZ 헤더와 H512×W768×19 형식, 합성 19채널 projection의 FP32 동등성과 추가 16채널 gradient, 기존 Focal + Dice 재사용을 확인했다. Train·Validation NPZ와 로더가 생성한 Binary GT를 합산한 지문은 각 분할에서 T02 기록과 일치했다. 원본 통계 함수로 Train 374장만 계산한 통계는 `runs/segformer/SF-MM-M01_preflight/train_normalization.json`에 저장했다. SHA-256은 `65f6c79ce7309448c74515437587f04cb65c6e1299124a0f043c35f1bb96530d`이다.

로컬에 Transformers·safetensors와 T02의 실제 `initial_rgb_loss_v1` 파일이 없으므로 실제 SegFormer의 확장, save/reload, CPU/GPU 출력 검증 및 RGB full-model 실행은 서버에서 수행한다. 합성 텐서 상태의 직렬화·재로딩과 Common Evaluator의 메타데이터 검증 경로는 로컬에서 확인했다. 원본 10개 파일은 ZIP 바이트와 일치했다. 비교 결과는 같은 Split과 seed에서 관측한 Validation 결과로 보고한다.
