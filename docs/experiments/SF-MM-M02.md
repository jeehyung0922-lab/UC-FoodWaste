# SF-MM-M02 · S-SSA SegFormer-B0

**상태** RTX 5090 Smoke 및 20 Epoch 학습 완료. 공통 Validation 주 비교와 센서 제거 분석 완료. 단일 seed 42, 고정 Validation, 동일 학습 예산에서 얻은 잠정 결과다.

## 목적과 실험 통제

주 실험은 글로벌 Pixel FPR 2% 이내에서 19채널 Early Fusion(M01)과 19채널 S-SSA(M02)의 소형 이물질 탐지를 비교한다. 가설은 센서별 특징 추출과 Fusion이 소형·초소형 Polygon Recall을 높인다는 것이다. 고정 Validation에서 Epoch 20의 탐지 수와 FPR을 우선 비교하고 전체 Recall, AUsPRO, sPRO, IoU 및 Pixel Recall/Precision과 함께 해석한다. 보조 실험은 M02 Epoch 20 한 체크포인트의 센서 누락 민감도를 평가한다.

| 통제 항목 | 적용 조건 |
|---|---|
| 데이터 | 원본 NPZ `image`, RGB `[2,1,0]`, MSI `3–17`, Thermal `18`. 고정 Train 374·Validation 84, H512×W768, 기존 Binary GT 및 Polygon 242개 |
| 정규화 | M01 Train-only manifest 및 RGB 통계 재사용. 학습 전 Train NPZ 해시, Train/Validation NPZ·GT 합산 지문을 검사. Export 전 Validation NPZ 개별 SHA-256 검사 |
| 모델 | MiT-B0 Stage 1–4, 첫 Patch Embedding flatten/LayerNorm, MLP Decoder와 Classifier 유지 |
| 학습 | Focal gamma 2/alpha 없음 + foreground Dice, AdamW 6e-5/0.01, seed 42, 20 Epoch, batch 2, FP16 AMP(학습 Forward), FP32 Loss 계산 및 Validation, augmentation 없음, 고정 shuffle generator 42, 빈 Optimizer 상태 |
| 입력부 | S-SSA만 변경. 전체 19채널로 학습. 모달리티 Dropout 및 센서 존재 마스크 미적용 |
| 평가 | Common Evaluator v0.1. 주 비교 Epoch 20 full. 보조 후보 5·10·15·17·20에서 <5,000px 탐지 수, 전체 탐지 수, AUsPRO, 더 이른 Epoch 순으로 선정. 센서 제거 결과는 선정에 사용하지 않음 |

M01 기록의 Git revision은 `ee346bc`, 작업 트리는 dirty였다. 현재 작업의 기준 HEAD `1d0a5fa`와 비교한 추적 커밋 차이는 문서 2개였다. 서버의 dirty diff 원본은 확보되지 않아 당시 실행 코드를 완전히 재구성할 수 없다. 로컬 M01 초기 상태 파일과 정규화 파일은 기록 해시를 대조했다. `TEAM_AI_SSSA_SEGFORMER_HANDOFF_KO.md`는 로컬 저장소와 Downloads에서 찾지 못해 확인 가능한 이번 요청의 레이어 명세를 기준으로 구성했다.

## 구조와 초기화

Transformers 4.57.1의 `segformer.encoder.patch_embeddings[0].proj`를 교체한다. 첫 Patch Embedding은 S-SSA 출력 `(B,32,128,192)`를 flatten한 뒤 기존 LayerNorm에 전달한다. RGB·Thermal은 Conv2D 7/4/3, MSI는 2×2 평균 풀링 → Conv3D(깊이축 15개 분광 밴드, 커널 9×1×1) → 3D CBAM → 240채널 flatten → stride 2 Conv2D를 사용한다. 세 분기의 32채널씩을 결합한 뒤 96→32→32→32의 Conv2D+BN+SiLU+CBAM2D를 적용한다. CBAM은 Channel → Spatial 순서로 계산한다. 공유 MLP에는 bias를 사용하며 Spatial convolution은 bias 없이 padding 3을 적용한다. 이 구현은 S-SSA의 SegFormer 변형이다. [Transformers 4.57.1 소스](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/segformer/modeling_segformer.py)

`initial_mm_m01_v1`의 파일과 M01 Run 기록을 대조한다. 기존 projection weight·bias를 제외한 파라미터와 버퍼는 텐서 단위로 비교한다. 새 Stem은 격리된 CPU RNG와 seed 42에서 PyTorch Conv/Linear 및 BN 기본 초기화를 사용한다. 학습 루프는 모델 로딩 뒤 seed를 다시 설정하고 별도 DataLoader generator를 쓴다. 초기 config와 safetensors의 SHA-256, 원천 상태와 초기화 정책을 별도로 기록한다. 매 Epoch 체크포인트에는 전용 로더에 필요한 구조, 초기화, 채널·정규화 정보, Validation NPZ 지문, 체크포인트 SHA-256이 들어간다. 신규 열에는 Train/Validation CUDA 피크 할당 메모리를 각각 기록한다.

## RTX 5090 실행

저장소 루트 PowerShell에서 실행한다. 기존 서버 default 가상환경을 사용한다. `$masks`는 M01에서 사용한 평면 Binary PNG 폴더로 지정한다. Train과 Validation에 다른 경로를 사용했다면 `--val-masks`에 기존 Validation 폴더를 지정한다. 각 출력 경로는 새 경로여야 한다.

```powershell
$py = 'C:\Users\pepslab\venvs\user4\default\Scripts\python.exe'
$root = 'runs/segformer'
$m01 = "$root/SF-MM-M01"
$run = "$root/SF-MM-M02"
$m01Init = "$root/initial_mm_m01_v1"
$init = "$root/initial_mm_m02_v1"
$norm = "$root/mm_m01_train_normalization.json"
$npz = 'data/multimodal/images'
$masks = 'data/data_processed/masks'
$code = 'SegFormer/research/sssa_experiment.py'
$assets = 'runs/common_evaluation/validation_assets'

& $py -c "import torch, transformers, safetensors; print(torch.__version__, torch.version.cuda, transformers.__version__); print(torch.cuda.get_device_name(0))"
& $py $code initialize --m01-config "$m01/run_config.json" --m01-initial $m01Init --out $init
if ($LASTEXITCODE -ne 0) { throw 'M02 initialization failed' }
& $py $code smoke --m01-config "$m01/run_config.json" --initial-state $init --device cuda
if ($LASTEXITCODE -ne 0) { throw 'M02 GPU Smoke failed' }
```

Smoke는 별도의 합성 입력에서 native full 및 명시적 full, 모드 연속 호출, OFF 분기 미호출·0 feature, 모델/BN 불변을 검사한다. B=2, H512×W768의 full 경로에서 FP16 AMP Forward/Backward, 분기·CBAM·Fusion gradient, Optimizer 파라미터 포함, 피크 할당 메모리를 확인한다. 초기 상태 저장/재로딩 후 출력 일치 검증도 별도로 수행한다. OOM이면 실제 배치·해상도·Pool·정밀도 및 오류를 기록하고 검수한다.

Smoke 결과 승인 후 실행한다.

```powershell
& $py $code train --m01-config "$m01/run_config.json" --initial-state $init --normalization-manifest $norm --npz-dir $npz --masks $masks --val-masks $masks --out $run
if ($LASTEXITCODE -ne 0) { throw 'M02 training failed' }
foreach ($e in @(5,10,15,17,20)) {
    $epoch = 'epoch_{0:000}' -f $e
    $maps = "$run/evaluation/$epoch/probabilities"
    & $py $code export --checkpoint "$run/checkpoints/$epoch" --npz-dir $npz --out $maps
    if ($LASTEXITCODE -ne 0) { throw "Full export failed: $epoch" }
    & $py common_evaluator/main.py evaluate --model "SF-MM-M02 $epoch full" --maps $maps --assets $assets --out "$run/validation/$epoch"
    if ($LASTEXITCODE -ne 0) { throw "Validation failed: $epoch" }
}
& $py common_evaluator/main.py compare --out "$run/architecture_comparison/epoch_020" "$root/multimodal_comparison/evaluations/epoch_020" "$run/validation/epoch_020"
& $py $code benchmark --m01-checkpoint "$m01/checkpoints/epoch_020" --m02-checkpoint "$run/checkpoints/epoch_020" --out "$run/architecture_comparison/benchmark.json"
```

M01 평가 경로는 동일한 평가 자산과 프로토콜을 검증한 기존 결과로 지정한다. 크기·재질 및 Region 대응에는 각 평가의 `per_region_metrics.csv`, 그룹에는 `group_metrics.csv`를 사용한다. M01 Epoch 20 잠정 기준은 전체 233/242(96.28%), 소형 33/42(78.57%), 초소형 6/12(50.00%), AUsPRO 0.922995, IoU 87.28%, FPR 1.9947%다. 학습 시간은 각 Run의 `epochs.csv`에서 합산한다. 공통 벤치마크는 동일 합성 배치에서 FP32 full forward 시간, 파라미터 수, 추론 피크 할당량을 기록한다. M01의 정식 학습 피크 메모리는 기존 학습 기록에 없다.

## Epoch 20 추론 전용 센서 제거

```powershell
$modes = "$run/modality_ablation/epoch_020"
foreach ($mode in @('full','no_msi','no_thermal','rgb_only')) {
    & $py $code export --checkpoint "$run/checkpoints/epoch_020" --npz-dir $npz --mode $mode --out "$modes/$mode/probabilities"
    if ($LASTEXITCODE -ne 0) { throw "Sensor mode export failed: $mode" }
}
& $py SegFormer/research/evaluate_sssa_ablation.py --modes $modes --assets $assets --out "$modes/analysis"
```

분석은 동일한 체크포인트, config, 입력 명세, NPZ 지문과 공통 Validation을 대조한다. `fixed_threshold/`는 full에서 선정한 Threshold로 네 모드를 평가하고 FPR 초과 여부를 보존한다. AUsPRO는 곡선 지표이므로 `fpr_controlled/`에 기록한다. 이 폴더는 각 모드에 Common Evaluator의 기존 규칙으로 선정한 Threshold를 적용한다. 두 폴더에 크기·재질·그룹별 집계와 다섯 방향 비교의 Region ID별 신규 탐지/미탐을 저장한다. 센서 제거 효과는 전체 채널로 학습한 M02의 조건부 의존도다. 독립 센서 학습의 성능, 센서별 순수 기여의 합, Early Fusion 대비 누락 대응력은 이번 설계로 측정할 수 없다.

## 로컬 검증과 한계

로컬 기존 환경(PyTorch 2.15.0 CPU)에서 Stem 합성 테스트로 분기별 shape, 실험 해상도의 meta shape, 센서 모드, 정확한 0 feature, 상태/BN 불변 및 Focal + Dice gradient를 검증했다. 기존 Validation 확률맵 동일 사본을 네 모드에 공급하는 분석 통합 검증으로 Threshold 두 방식의 분리와 242개 Region ID 대응을 확인했다. 이는 M02의 성능 측정과 별개다. 로컬에 Transformers 및 safetensors가 없어 실제 SegFormer 초기 상태 생성·전용 체크포인트 재로딩, CUDA AMP·메모리, 실제 M02 export는 서버 검증 대상이다. 잠정 결과는 단일 seed와 고정 Validation에 한정한다.
## 실행 산출물 검증

- M01·M02의 40개 Epoch 체크포인트 SHA-256을 `epochs.csv` 및 입력 명세와 대조했다. 두 초기 체크포인트에서 공통 텐서 206개가 dtype·shape·바이트 단위로 일치했다. 기존 projection의 weight·bias 2개가 제거되고 신규 Stem 상태 62개가 추가됐다. 신규 Stem은 seed 42에서 격리한 CPU RNG와 PyTorch Conv·Linear·BatchNorm 기본 초기화를 사용했다는 기록을 확인했다.
- Loss, Seed, AMP, Optimizer, 학습률, 배치, 20 Epoch, Train·Validation NPZ/GT 합산 지문 및 정규화 Manifest 기록이 일치했다. Common Evaluator v0.1의 소스·프로토콜과 Split·GT·Polygon 자산 해시 및 Validation 84장·Polygon 242개 대응을 검증했다. M01 당시 서버 dirty 변경분 전체와 Train 지문의 독립 재산출은 미확인이다.
- M02 Full 후보 5개 및 센서 분석 모드 4개에서 각각 84장과 평가 Manifest의 입력 해시를 대조했다. Epoch 20 주 실험 Full과 센서 분석용 Full의 확률맵 SHA-256이 84/84 일치했다. 별도로 Export한 두 입력 메타데이터에는 각 호출의 추론 시간 기록이 있다.
- RTX 5090 Smoke는 초기 상태 생성 후 정상 종료했다는 서버 보고를 반영했다. 입력 `[2,19,512,768]`, logits `[2,2,512,768]`, 합성 Loss `0.874367356300354`, 전체 3,833,469 / Stem 123,547 파라미터, 모드 검증 true, 피크 할당 1,988,637,184 bytes다. Smoke, 정식 학습 및 추론 벤치마크의 메모리는 각각 다른 측정이다.

## 주 실험 · Epoch 20 full

| 지표 | M01 Early Fusion | M02 S-SSA | M02 − M01 |
|---|---:|---:|---:|
| Threshold | 0.087 | 0.185 | +0.098 |
| 전체 Region Recall | 96.2810% · 233/242 | 95.0413% · 230/242 | −1.2397%p · −3 |
| <5,000 px | 78.5714% · 33/42 | 76.1905% · 32/42 | −2.3810%p · −1 |
| <1,000 px | 50.0000% · 6/12 | 58.3333% · 7/12 | +8.3333%p · +1 |
| AUsPRO | 0.922995 | 0.911359 | −0.011636 |
| sPRO | 96.6581% | 95.5261% | −1.1320%p |
| IoU | 87.2809% | 85.7177% | −1.5632%p |
| Pixel Recall | 96.4214% | 94.7126% | −1.7088%p |
| Pixel Precision | 90.2029% | 90.0257% | −0.1772%p |
| Pixel FPR | 1.9947% | 1.9988% | +0.0040%p |

| Epoch | M01 전체 / 소형 / 초소형 | M02 전체 / 소형 / 초소형 |
|---|---:|---:|
| 5 | 233 / 33 / 6 | 225 / 27 / 4 |
| 10 | **235 / 35 / 7** | 216 / 17 / 2 |
| 15 | 232 / 33 / 6 | 225 / 27 / 4 |
| 17 | 229 / 30 / 5 | 229 / 30 / 6 |
| 20 | 233 / 33 / 6 | **230 / 32 / 7** |

보조 규칙은 M01 Epoch 10과 M02 Epoch 20을 선정했다. T02 → M01 → M02의 Epoch 20 탐지 수는 전체 231 → 233 → 230, 소형 32 → 33 → 32, 초소형 6 → 6 → 7이다. M02의 Epoch 20 Train/Validation Loss는 0.168032/0.355539로 M01의 0.116895/0.323146보다 높았다. T02는 0.121138/0.370596이었다. M02의 Validation Loss 최저는 Epoch 17의 0.349935였지만 Epoch 20에서 전체 탐지는 229 → 230, 소형은 30 → 32로 늘고 IoU는 86.26% → 85.72%로 낮아졌다. Loss와 FPR 제약에서의 지표가 서로 다른 Epoch를 선호했다. 입력부 가중치 보존 차이, 신규 Stem 초기화, 학습 데이터 규모, MSI 평균 풀링, BN 및 Attention 최적화 특성은 검증할 가설이다.

### Region 및 그룹별 오류

공통 탐지 228, 공통 미탐 7, 신규 탐지 2, 신규 미탐 5였다. 공통 미탐 7개는 모두 5,000px 미만이었다. M02가 새로 탐지한 두 영역은 soft plastic `image000118:p003`(680px, overlap 0 → 65.74%)과 `image000119:p006`(1,052px, 0.19 → 16.83%)이다. 새로 놓친 영역에는 hard plastic `image000160:p002`(19,509px, 43.92 → 0%)와 glass `image000360:p005`(4,574px, 88.87 → 0%)가 포함된다. 재질별 탐지 수는 glass 97/100 → 96/100, hard plastic 31/32 → 29/32, soft plastic 59/64 유지, metal 46/46 유지였다.

Group A/B/C/D FPR은 2.9880 → 2.8135%, 0.2820 → 0.3164%, 0.1520 → 0.2288%, 2.3368 → 3.1127%였다. 글로벌 상한을 적용했으며 탐지는 A에서 2개, D에서 1개 줄었다. Group B 오탐 이미지는 2 → 1장이다. 공식 GT 기준 `image000300`은 20,609 → 24,882 FP px, `image000303`은 1,570 → 0 FP px였다. `image000300`의 기존 Annotation 누락 의심 판정과 공식 GT는 유지했다.

## 센서별 의존도 · M02 Epoch 20

### Full Threshold 고정

| 모드 | Threshold | 전체 / 소형 / 초소형 탐지 | Pixel Recall | Precision | IoU | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Full | 0.185 | 230 / 32 / 7 | 94.71% | 90.03% | 85.72% | 1.9988% |
| No MSI | 0.185 | 182 / 16 / 4 | 78.67% | 88.02% | 71.06% | 2.0389% |
| No Thermal | 0.185 | 212 / 30 / 6 | 71.42% | 86.73% | 64.38% | 2.0817% |
| RGB-only | 0.185 | 97 / 16 / 4 | 38.50% | 62.22% | 31.21% | 4.4532% |

### FPR 제약 아래 모드별 Threshold 재선정

| 모드 | Threshold | 전체 / 소형 / 초소형 탐지 | Pixel Recall | Precision | IoU | FPR | AUsPRO |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 0.185 | 230 / 32 / 7 | 94.71% | 90.03% | 85.72% | 1.9988% | 0.911359 |
| No MSI | 0.193 | 182 / 16 / 4 | 78.44% | 88.22% | 71.00% | 1.9959% | 0.691890 |
| No Thermal | 0.201 | 211 / 30 / 6 | 71.13% | 87.16% | 64.39% | 1.9955% | 0.820538 |
| RGB-only | 0.714 | 65 / 7 / 1 | 23.38% | 69.01% | 21.16% | 1.9997% | 0.186940 |

분모는 전체 242, 소형 42, 초소형 12다. FPR 제약하에서 Full → No MSI의 탐지 순변화는 전체/소형/초소형 −48/−16/−3, Full → No Thermal은 −19/−2/−1, Full → RGB-only는 −165/−25/−6이었다. No Thermal → RGB-only는 −146/−23/−5, No MSI → RGB-only는 −117/−9/−3이었다. 예를 들어 Thermal 제거 시 전체 신규 탐지 4개와 신규 미탐 23개가 동시에 발생했다. 그룹별로 RGB-only의 FPR을 재선정해도 Group B FPR은 1.4999%로 Full의 0.3164%보다 높았다. MSI 제거의 Region Recall 감소가 더 컸고 Thermal 제거의 Pixel Recall 감소가 더 컸다. 이 차이는 전체 센서로 학습된 체크포인트의 조건부 누락 민감도이며 센서별 순수 기여로 합산할 수 없다.

## 연산 비용

| 항목 | M01 | M02 |
|---|---:|---:|
| 전체 파라미터 | 3,739,746 | 3,833,469 |
| Stem 파라미터 | 29,824 | 123,547 |
| Train 시간 합계 / Epoch 평균 | 1,570.09 s / 78.50 s | 1,664.63 s / 83.23 s |
| Validation 시간 합계 | 346.34 s | 334.15 s |
| CUDA FP32 Forward | 2.463 ms/장 | 4.727 ms/장 |
| 추론 GPU 피크 할당 | 777,961,984 bytes | 778,360,320 bytes |
| 정식 학습 GPU 피크 할당 | 기록 없음 | 2,063,630,848 bytes |

벤치마크는 RTX 5090 서버의 CUDA에서 합성 H512×W768, batch 2, FP32, warm-up 3회 및 측정 10회로 실행됐다. Forward와 logits 정렬을 포함하며 전송과 I/O는 측정 범위에서 제외됐다. M02는 이 측정에서 약 1.92배의 Forward 시간이 걸렸다. 카메라 전체 파이프라인의 지연시간은 별도 측정이 필요하다.

## 결론과 다음 검증

동일 학습 예산에서 M01이 전체·소형 탐지와 IoU에서 앞섰고, M02는 초소형 한 영역을 더 탐지했다. M02는 두 보조 센서를 모두 사용할 때 가장 많은 영역을 탐지했다. 후속 검증은 반복 seed로 초소형 차이의 안정성을 확인하고, 같은 센서·학습 예산에서 Stem 초기화의 영향을 별도로 통제하는 방향을 제안한다.

`runs/segformer/sssa_comparison/`에 비교 JSON·CSV, Epoch별 평가, 고정·재선정 Threshold 분석, 크기·재질·그룹 성능, Region 대응과 RGB Overlay 7개를 저장했다.
