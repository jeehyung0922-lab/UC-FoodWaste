# SF-MM-M02 · S-SSA SegFormer-B0

**상태** 구현 및 로컬 합성 검증 완료. RTX 5090 Smoke, 정식 학습 및 M02 성능은 미측정이다.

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
