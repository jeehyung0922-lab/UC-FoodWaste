# SF-MM-M01 · SegFormer-B0 RGB + MSI + Thermal Early Fusion

**상태** 20 Epoch 학습 산출물 검증 및 공통 Validation 평가 완료. 모든 결과는 단일 seed 42의 잠정 결과다.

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

기존 갈래의 보조 후보 선정 기준을 사용한다. 소형 탐지 수 → 전체 탐지 수 → AUsPRO → 더 이른 Epoch다.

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
## Validation 결과

Epoch 20을 주 비교로 고정했다. Common Evaluator v0.1의 글로벌 Pixel FPR ≤2% 제약과 기존 Threshold 선정 순서(전체 Region Recall, sPRO, 높은 Threshold)를 그대로 적용했다. M01 다섯 후보를 새로 평가하고 기존 T02 다섯 후보는 입력과 평가기 해시 일치 확인 후 재사용했다.

| 지표 | T02 RGB | M01 19채널 | M01 − T02 |
|---|---:|---:|---:|
| Threshold | 0.140 | 0.087 | −0.053 |
| 전체 Region Recall | 95.4545% · 231/242 | 96.2810% · 233/242 | +0.8264%p · +2개 |
| 미탐지 Polygon | 11 | 9 | −2개 |
| <5,000 px Recall | 76.1905% · 32/42 | 78.5714% · 33/42 | +2.3810%p · +1개 |
| <1,000 px Recall | 50.0000% · 6/12 | 50.0000% · 6/12 | 0%p · 0개 |
| AUsPRO | 0.915726 | 0.922995 | +0.007269 |
| sPRO | 95.9398% | 96.6581% | +0.7183%p |
| IoU | 85.2463% | 87.2809% | +2.0346%p |
| Pixel Recall | 94.1840% | 96.4214% | +2.2374%p |
| Pixel Precision | 89.9831% | 90.2029% | +0.2198%p |
| Pixel FPR | 1.9970% | 1.9947% | −0.0023%p |

| Epoch | T02 소형 / 전체 탐지 | M01 소형 / 전체 탐지 |
|---|---:|---:|
| 5 | 26/42 · 225/242 | 33/42 · 233/242 |
| 10 | 31/42 · 230/242 | **35/42 · 235/242** |
| 15 | **33/42 · 232/242** | 33/42 · 232/242 |
| 17 | 32/42 · 231/242 | 30/42 · 229/242 |
| 20 | 32/42 · 231/242 | 33/42 · 233/242 |

보조 규칙에서 T02 Epoch 15와 M01 Epoch 10이 선정됐다. M01 Epoch 19의 Validation Loss가 0.26022로 해당 Run에서 가장 낮았으며 사전에 정한 후보 밖이므로 보조 선정에서 제외했다. Epoch 20 Train/Validation Loss는 T02 0.12114/0.37060, M01 0.11689/0.32315였다. 기록된 Train 시간 합계는 각각 1,106.4초와 1,570.1초였다.

## Region 대응과 오탐

- 크기별 탐지는 1,000–4,999 px 26/30 → 27/30, 5,000–9,999 px 37/38 → 38/38, 10,000 px 이상 162/162 → 162/162였다. 재질별로는 hard plastic 30/32 → 31/32, soft plastic 58/64 → 59/64, glass 97/100 및 metal 46/46 유지였다.
- 신규 탐지는 `image000006:p003`(hard plastic, 7,982 px), `image000166:p002`(soft plastic, 1,735 px), `image000360:p002`(glass, 746 px)였다. 신규 미탐은 `image000005:p005`(glass, 925 px)였다. 두 모델 공통 미탐 8개는 모두 5,000 px 미만이고 그중 5개는 1,000 px 미만이었다.
- 746 px 유리 Polygon의 overlap은 0% → 100%였고, 같은 이미지의 별도 유리 Polygon `image000360:p006`은 0% → 8.94%로 탐지 기준에 미달했다. 반대로 925 px 유리 Polygon은 12.43% → 0%였다. 이 사례 쌍은 같은 재질 안에서도 입력 추가에 따른 변화가 영역마다 달랐음을 보여준다.
- 그룹 A/B/C/D의 Pixel FPR은 각각 2.9727% → 2.9880%, 0.2143% → 0.2820%, 0.1502% → 0.1520%, 2.6068% → 2.3368%였다. 글로벌 FPR 상한은 전체 배경 픽셀에 적용된다. 전체 Region 탐지 증가 2개는 A에서 관측됐다. B에는 공식 GT Region이 없어 Region Recall을 정의할 수 없다.
- Group B의 `image000300` FP는 16,852 → 20,609 px(+3,757 px)였다. 기존 Annotation Audit의 주석 누락 의심을 유지하고 공식 GT 기준 FP 그대로 집계했다. `image000303`의 FP는 0 → 1,570 px였고 B의 FP 발생 이미지는 1/20 → 2/20이었다.

## 검증 근거와 GPU Smoke

- 실제 로컬 파일에서 Validation 확률맵 840개(모델·Epoch당 84개)의 이름과 SHA-256, 10개 후보 가중치의 SHA-256, 입력 메타데이터 및 평가기 소스·프로토콜 해시를 대조했다. 고정 Split, Polygon 원본 CSV의 기록 해시, Region Manifest, Binary GT와 Polygon 픽셀 아카이브 해시가 동일했고 242개 Region의 ID·면적·재질을 대조했다.
- 두 Run의 Focal + Dice, seed, LR, 배치, AMP, 셔플, 빈 초기 Optimizer 상태와 Train/Validation 입력·GT 지문 기록이 일치했다. 의도된 변경은 19채널 입력과 첫 Projection 확장, MSI·Thermal의 Train-only 정규화였다. 로컬에서 확장 초기 가중치와 설정 파일 해시, Projection `[32,19,7,7]`의 추가 16채널이 정확히 0임을 확인했다. 정규화 기록 해시와 Train ID 374개도 대조했다.
- RGB 공통 초기 파일은 로컬에 없었다. M01에 포함된 시작 상태의 RGB 식별 정보는 T02 Run 기록과 일치한다. 원본 RGB 텐서 전체와의 대조는 아래 서버 Smoke 기록에 근거한다. T02(`a6475db`)와 M01(`ee346bc`)은 기록된 Git revision이 다르고 양쪽 모두 dirty였다. 전체 서버 변경분, 데이터 지문 재산출 및 정규화 통계 재계산은 미검증이다.
- RTX 5090 서버 Smoke 기록에서 전체 상태 텐서 검증이 통과했다. CUDA 기본 TF32의 raw logits 최대 절대 차이는 `2.639833837747574e-05`였다. CUDA IEEE FP32와 CPU FP32에서 각각 동일 백엔드 내부 비교 최대 차이는 0이었다. AMP Backward와 추가 16채널 gradient가 통과했고 합성 배치 피크 GPU 할당량은 `1431101440` bytes였다. 기존 허용오차를 유지했고 IEEE 설정은 Smoke 진단에 사용했다. 실제 학습 설정은 FP16 AMP로 기록됐다.

## 해석과 후속 실험

단일 seed 42의 Validation 결과에서 19채널 Early Fusion은 Epoch 20의 IoU와 전체 Region Recall을 높였고, 소형 탐지는 순증 1개였다. 초소형 탐지 수는 같았고 해당 Region 구성이 바뀌었다. MSI와 Thermal의 개별 기여 및 반복 seed 안정성은 미확인이다. S-SSA 검증 시 M01과 동일한 19채널, 데이터·정규화, Loss, 학습 예산과 평가 규칙을 고정하고 Fusion 방식을 비교한다. 소형·초소형 탐지 수, 신규 미탐과 Group B FP를 사전에 확인 항목으로 두고, 센서 개별 기여는 RGB+MSI와 RGB+Thermal의 별도 비교로 검증할 수 있다.

로컬 산출물은 `runs/segformer/multimodal_comparison/`의 `comparison.json`, `epoch20_comparison.csv`, `all_epoch_metrics.csv`, `secondary_selection.csv`, `size_material_recall.csv`, `group_metrics.csv`, `epoch20_region_changes.csv`, `epoch20_image_fp.csv`, 비교 PNG 6개와 검증용 RGB Overlay 4개에 보존했다.
