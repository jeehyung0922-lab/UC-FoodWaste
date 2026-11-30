# SegFormer-B0 RGB Loss 비교 설계

**상태** T01–T04의 20 Epoch 학습 및 공통 Validation 후보 20개 평가 완료. 주 비교는 Epoch 20, 보조 비교는 Epoch 5·10·15·17·20이다. 결과는 단일 seed 42의 Validation 관측이며 최종 Loss는 검수 대기다. [T01 최초 수렴 분석](SF-RGB-T01.md)

## 목적과 연구 질문

SegFormer-B0 RGB의 소형 이물질 Region Recall을 기존 Common Evaluator의 글로벌 Pixel FPR ≤2%에서 개선할 수 있는지 검증한다. 대조군은 `SF-RGB-T01`이다. `SF-RGB-R01`은 기존 팀원 체크포인트의 추론 재현 기록으로 사용한다. Binary GT, Polygon Annotation, 고정 Split 및 평가 프로토콜을 유지한다. 추가 Annotation 조사·수정, YOLO 실험 및 Test 평가는 이번 연구 범위에서 제외한다.

## 사전 분석 결론

| Train Polygon 면적 (512×768) | 개수 | 개수 비중 | Polygon 면적 합 | 면적 비중 |
|---|---:|---:|---:|---:|
| <1,000 px | 37 | 3.57% | 22,373 px | 0.095% |
| 1,000–<5,000 px | 126 | 12.16% | 350,241 px | 1.485% |
| 5,000–<10,000 px | 162 | 15.64% | 1,204,515 px | 5.107% |
| ≥10,000 px | 711 | 68.63% | 22,006,637 px | 93.313% |

- Train 374장(정상 90장, 이물질 284장)에 Polygon 1,036개가 있다. 5,000 px 미만은 **163개(15.73%)**, 면적 비중 **1.58%**다. Validation 미탐 13개 중 12개가 이 구간이다. 픽셀 기여가 작은 영역의 탐지 개선을 검증할 근거이며, 미탐 원인은 아직 확정하지 않았다.
- Polygon 픽셀 합 23,583,766 px, 중복 제거 합집합 23,583,652 px, Binary GT 전경 23,788,796 px다. 불일치 119장, 전역 IoU **99.1364%**, XOR **205,432 px**(Binary GT 전경 대비 **0.8636%**)였다.
- `image000425`의 첫 Polygon은 원본 연속점 `(592.89,785.38) → (1265.17,155.66)`, `image000492`의 두 번째 Polygon은 `(5,681) → (393,1023)`에 긴 대각선을 포함한다. 두 이미지에서 범위 밖 꼭짓점은 0개였다. 원본 격자에서 이미 IoU가 각각 33.8702%, 87.7523%였다. 평가기는 범위 밖 점을 거부하고 유효 점을 원래 순서로 채운 뒤 nearest로 리사이즈한다. 확인한 차이는 평가기의 Clipping·Resize 단계에서 새로 발생한 것이 아니며, 원본 Polygon 내보내기와 Binary GT 제작 단계 중 어느 쪽이 실제 물체 경계에 더 가까운지는 확정하지 않았다.
- 기존 Annotation 감사는 종료한다. 현재 Binary GT 및 Polygon을 보존한다. Size-aware는 GT 안에서만 Polygon 정보를 사용한다. 분석 근거는 로컬 `runs/segformer/train_dataset_analysis/`와 그 아래 `gt_polygon_discrepancy/`에 보존돼 있다.

## Loss별 수식과 가설

정렬한 두 클래스의 FP32 logits에서 픽셀 `i`의 이물질 softmax 확률은 `p_i`, 실제 클래스 확률은 `p_t,i`, 이진 GT는 `y_i`다. 합은 원본과 동일하게 배치 및 공간 전체 픽셀을 대상으로 한다. `CE_i = −log(p_t,i)`, `TP = sum(p_i × y_i)`, `FP = sum(p_i × (1 − y_i))`, `FN = sum((1 − p_i) × y_i)`다.

- **SF-RGB-T01 · CE + Dice**
  `mean(CE_i) + 1 − (2TP + 1) / (2TP + FP + FN + 1)`. 기존 `segmentation_loss`와 동등한 대조군이다. 실제 구현에서는 원본의 `sum(p) + sum(y) + 1` 분모 표현과 집계 순서를 보존한다.
- **SF-RGB-T02 · Focal + Dice**
  `mean((1 − p_t,i)^2 × CE_i) + DiceLoss`. `gamma=2`, 별도 클래스 alpha 가중치는 없다. 쉬운 픽셀의 기여를 줄였을 때 낮은 확률로 미탐한 소형 Region의 Recall이 올라가는지 검증한다.
- **SF-RGB-T03 · CE + Tversky**
  `mean(CE_i) + 1 − (TP + 0.5) / (TP + 0.3×FP + 0.7×FN + 0.5)`. alpha=beta=0.5의 진단 케이스가 원본 Dice(+1)와 대수적으로 일치한다. 높은 FN 페널티의 소형 Recall 개선과 FPR 부담을 함께 본다.
- **SF-RGB-T04 · Size-aware CE + Dice**
  `sum(w_i × CE_i) / sum(w_i) + DiceLoss`. Dice 항에는 가중치를 적용하지 않는다. 면적에 따라 소형 GT 픽셀의 CE 기여를 높였을 때 소형 Region Recall이 개선되는지 검증한다.

### T04 Weight Map 계약

1. Train 374개 ID만 고정 CSV에서 선택한다. 기존 Common Evaluator와 동일하게 원본 Polygon을 H1024×W1536에서 채우고 nearest로 H512×W768에 맞춘다. **GT와 교차하기 전** Polygon 래스터 전체 면적으로 구간을 정한다.
2. 모든 픽셀을 1로 초기화한다. <1,000 px Polygon은 4, 1,000–<5,000 px는 2, ≥5,000 px는 1을 부여한다. 겹치는 Polygon에는 최대 가중치를 적용한다.
3. 공식 Binary GT에서 배경인 위치는 항상 1로 되돌린다. Polygon 밖의 GT 전경도 1이다. Binary GT는 기존 로더와 같은 nearest 및 이진화로 읽으며 원본 라벨이나 마스크 파일을 수정하지 않는다.
4. 새 실행 경로에 이미지 ID별 H512×W768 `uint8` NPY Weight Map과 Manifest를 생성하는 방식으로 설계한다. Manifest에는 374개 ID, Split·Train Annotation·GT·래스터화 소스 해시와 규칙, 파일별 해시를 기록한다. 학습 로더는 현재 샘플 ID로 일대일 대응하고 누락·중복·다른 Split·Shape·값·해시 불일치 시 중단한다. Validation에는 Weight Map을 붙이지 않는다.

## 원본 코드 확인과 구현 파일

원본 [`SegFormer/segformer.py`](../../SegFormer/segformer.py)의 `segmentation_loss`(175행)는 CE와 배치 전경 soft Dice를 합산한다. `train`(201행)은 226–243행에서 기존 AMP 학습과 epoch별 평균 총 Loss를 기록하고 마지막 epoch만 `save_pretrained`로 저장한다. Validation 평가와 best 선택은 없다. `main`(337행)의 `train` CLI에는 `--epochs`, `--encoder`, `--encoder-revision` 등이 있으나 Loss 선택 옵션은 없다. [`dataset.py`](../../SegFormer/dataset.py)의 `TrainingMasks`와 원본의 `Samples`, `assemble_model`, `aligned_logits`, 체크포인트 형식과 `export`를 재사용할 수 있다.

| 구현 파일 | 역할 |
|---|---|
| `SegFormer/research/train_rgb_loss.py` | 별도 학습 진입점. 원본 데이터·모델·내보내기 함수 재사용, 구간별 체크포인트와 로그 관리. 원본 스크립트 및 경로는 유지 |
| `SegFormer/research/losses.py` | Loss별 FP32 계산, 매개변수 검증, 총 Loss 및 항별 값 반환 |
| `SegFormer/research/build_train_weight_maps.py` | Train 전용 Weight Map과 해시 Manifest 생성, 원본 GT·Annotation 읽기 전용 |
| `SegFormer/research/summarize_loss_runs.py` | 기존 Common Evaluator 결과와 epoch 기록 결합, 크기·재질 집계와 곡선 생성 |

외부 학습 진입점의 학습 루프는 원본과 동등한 계산·순서를 유지하도록 검증한다. Model monkey patch나 evaluator 수정은 사용하지 않는다. T04에서만 학습 샘플에 ID로 Weight Map을 결합한다.

## 공통 통제와 T01 수렴 확인

- 같은 MiT-B0 Encoder revision과 해시를 사용하고, 시작 시드에서 초기화한 **Encoder와 2-class Decoder 전체 상태**를 공통 시작점으로 저장해 네 실험에서 해시를 확인한다. 기존 RGB fine-tuned 체크포인트는 재현 기준 참조로 둔다. 초기화 직후 학습 RNG를 일관되게 설정하고, 동일 seed와 DataLoader 순서, 새 optimizer·GradScaler 상태로 시작한다.
- 원본 기준 후보는 RGB, H512×W768, ImageNet 정규화, seed 42, batch 2, AdamW, LR `6e-5`, weight decay `0.01`, CUDA AMP, 동일 데이터·augmentation 설정이다. 실제 패키지·GPU·결정성 설정까지 기록한다. 비교에서 바뀌는 요인은 Loss로 제한한다.
- 기존 팀 학습은 20 epochs, 마지막 체크포인트 저장이다. 로컬과 팀원 ZIP에서 기준 Epoch별 Loss CSV를 확보하지 못했으므로 기존 학습의 수렴은 미판정이다.
- 승인된 T01 진단에서 역사적 20 epoch 구간을 관찰하는 안을 제안한다. epoch별 총 Loss와 CE/Dice 항, 소요 시간, 체크포인트 해시를 저장한다. Validation 평가 일정은 진단 전에 기록하고, 평가 epoch마다 FP32 확률맵 84장을 원본 export 규격으로 생성해 별도 기존 Common Evaluator에 연결한다. 금지된 Test 경로를 사용하지 않는다.
- T01의 Train Loss와 Validation 소형 탐지 개수·Recall·FPR·전체 Region Recall을 함께 보고, 끝 Epoch까지 개선되는지와 변동 폭을 확인한다. **진단 후 공통 Epoch 수, 평가 일정, 체크포인트 선정과 동률 정책을 한 번 확정**한다. 확정 조건이 진단과 다르면 동일 시작 상태에서 T01을 다시 실행하거나, 사전 확정 규칙을 완전한 T01 기록에 적용할 수 있는지 먼저 검토한다. 그 뒤 동일 기준으로 T02–T04를 비교한다. 서로 다른 Loss 총값의 수치 크기는 모델 성능 지표로 비교하지 않는다.

## 평가 및 출력 계획

기존 Common Evaluator v0.1이 고정 Validation 84장에서 글로벌 FPR ≤2%를 적용하고, Region Recall → sPRO → 높은 Threshold 순으로 선택한다. 체크포인트 선정과 Threshold 선정은 별도다. 선정된 Threshold에서 전체 Region Recall, <5,000 px 및 <1,000 px Region Recall과 검출 개수, AUsPRO, sPRO, IoU, Pixel Recall, Precision, FPR을 기록한다. <5,000 px 집계는 첫 두 구간의 **탐지 수와 전체 수를 합산**한다. 크기별·재질별 성능은 `per_region_metrics.csv`에서 집계하고 Group B 오탐도 함께 확인한다.

소형 Region Recall 개선을 주 목표로 두며, 허용 가능한 전체 지표 변동 폭은 T01 진단 후 사전 확정한다. 실행별 Git SHA와 dirty 상태, 환경, 초기·최종 가중치 해시, Loss 설정, Epoch·Validation 로그, 체크포인트, 확률맵과 평가 원본은 각각의 `runs/segformer/<실험 ID>/`에 보존한다.

## 서버 환경과 예상 CLI

사용자 제공 상태는 RTX 5090의 기존 default 환경에서 PyTorch **2.14.1+cu130**, Transformers **4.57.1**로 Validation 추론 **84/84 성공**이다. 이전 `2.9.1+cu128` 결과와 새 환경의 **평가 지표 수치 일치 여부는 미검증**이다. 향후 모델 실행에는 통합 default만 사용한다. 원본 `requirements.txt`를 일괄 설치하면 `torch==2.9.1`이 적용될 수 있으므로 사용하지 않는다. 아래 읽기 전용 점검으로 설치 상태를 확인하고, 실제 누락이 있으면 Torch 버전을 고정한 상태에서 개별 의존성 조정의 필요성을 별도로 보고한다. 평가기는 이미 준비된 별도 실행 환경 또는 배포본을 재사용한다.

```powershell
$py = 'C:\Users\pepslab\venvs\user4\default\Scripts\python.exe'
& $py -m pip check
& $py -c "import torch, transformers, numpy, PIL, safetensors; print(torch.__version__, torch.version.cuda, transformers.__version__)"
```

아래는 서버에서 저장소 루트를 기준으로 사용할 명령이다. 승인 후 기존 default Python으로 실행한다. `$masks`와 `$valMasks`는 실제 승인 마스크 경로로 설정한다. `--val-masks`에는 PNG가 바로 있는 폴더를 사용한다. 초기 상태 준비는 공통 1회이며, 아래 upstream revision은 기존 팀 학습 revision으로 확인된 값이 아니다. 승인된 로컬 MiT-B0 분류 Encoder를 지정하려면 `--encoder <로컬 폴더> --offline`을 쓴다.

```powershell
$init = 'runs/segformer/initial_rgb_loss_v1'
$npz = 'data/multimodal/images'
$masks = 'data/data_processed/masks'
$valMasks = 'data/data_processed/masks'
$split = 'SegFormer/data_split.csv'
& $py SegFormer/research/train_rgb_loss.py --create-initial-state --encoder nvidia/mit-b0 --encoder-revision 80983a413c30d36a39c20203974ae7807835e2b4 --out $init
$common = @('--npz-dir',$npz,'--masks',$masks,'--val-masks',$valMasks,'--split',$split,'--initial-state',$init,'--batch-size','2','--device','cuda','--epochs','20')
& $py SegFormer/research/train_rgb_loss.py @common --experiment SF-RGB-T01 --loss ce-dice --out runs/segformer/SF-RGB-T01
```

위 20 Epoch는 T01 첫 진단용이다. 이후에는 공통 Epoch를 확정한 뒤 `$common`에 반영한다. 아래 세 실행과 Map 생성은 후속 사용을 위한 예시다.

```powershell
$maps = 'runs/segformer/train_weight_maps_v1'
& $py SegFormer/research/build_train_weight_maps.py --split $split --annotations $annotations --masks $masks --out $maps
& $py SegFormer/research/train_rgb_loss.py @common --experiment SF-RGB-T02 --loss focal-dice --gamma 2 --out runs/segformer/SF-RGB-T02
& $py SegFormer/research/train_rgb_loss.py @common --experiment SF-RGB-T03 --loss ce-tversky --alpha-fp 0.3 --beta-fn 0.7 --smoothing 0.5 --out runs/segformer/SF-RGB-T03
& $py SegFormer/research/train_rgb_loss.py @common --experiment SF-RGB-T04 --loss size-aware-ce-dice --weight-maps $maps --out runs/segformer/SF-RGB-T04
```

로컬 생성본 `runs/segformer/train_weight_maps_v1/`에는 NPY 374개와 `manifest.json`이 있다. 서버 생성 시 `$annotations`에 승인된 원본 Polygon CSV 경로를 지정한다. 로컬 생성본을 사용할 때는 권한 있는 내부 전송 경로로 폴더 전체를 복사하고 서버에서 Manifest SHA-256을 대조한다. 로컬 Manifest의 SHA-256은 `10c796aba2d4611ae6985b95acbbf39fe925d93381907197ae1923280ee2859e`이다. 로더는 입력된 Train GT와 모든 NPY를 해시 검증한다. 공개 GitHub에는 원본, Map, 가중치를 올리지 않는다.

각 epoch에 Train/Validation Loss·항별 값, LR, Train 및 Validation 시간과 safetensors를 `epochs.csv`, `checkpoints/epoch_NNN/`에 남긴다. Validation Loss는 FP32에서 계산한다. T04의 Validation Loss는 Train Map을 적용하지 않은 단위 가중치 CE + Dice다. 체크포인트 선택은 자동으로 수행하지 않는다. 평가할 epoch를 지정해 원본 export와 Common Evaluator를 연결한다.

```powershell
$run = 'runs/segformer/SF-RGB-T01'
$epoch = 'epoch_020' # 평가할 epoch로 변경
$probs = "$run/probabilities/$epoch"
& $py SegFormer/segformer.py export --checkpoint "$run/checkpoints/$epoch" --npz-dir $npz --split $split --device cuda --out $probs
& $evalPy common_evaluator/main.py evaluate --model "SF-RGB-T01 $epoch" --maps $probs --assets $validationAssets --out "$run/validation/$epoch"
```

`summarize_loss_runs.py --run $run --out <새 경로>`는 Matplotlib이 있는 기존 로컬 환경에서 실행한다. 여러 실행은 `--run`을 반복한다. 요약기는 공통 초기 상태·학습 조건·데이터 식별자와 평가 provenance를 대조하고, 평가한 epoch만 평가 지표를 결합한다.

## 구현 검증 계획

1. CPU 고정 logits에서 T01의 Loss·gradient를 원본과 비교한다. Focal `gamma=0`과 균일 Weight Map이 각각 CE로 환원되는지, Tversky 대칭 설정이 제안된 스무딩에서 Dice로 환원되는지 검증한다.
2. 전경이 없는 배치, 극단 logits, 겹침, Polygon 밖의 GT 전경, GT 배경, 정확히 1,000·5,000 px에서 유한 Loss·gradient와 예상 가중치를 검증한다.
3. 실데이터 Train 374장으로 Map 분포·해시와 경계 조건을 확인한다. 같은 초기 상태·첫 배치에서 T01 원본 동등성과 네 경로의 유한 업데이트를 Smoke로 확인한다. 기존 코드와 Split의 해시를 대조한다.
4. Validation 확률맵 84장 및 메타데이터를 기존 평가기로 확인하고, epoch별 로그와 체크포인트·평가 결과의 대응을 검증한다. 새 환경 결과를 재현 기준과 대조할 수 있으면 별도로 기록한다.

## 2026-12-01 공통 평가 결과

네 `run_config.json`에서 다른 항목은 실험 ID, Loss, T04 Weight Map Manifest뿐이었다. 같은 초기 Encoder·Decoder 식별 해시, seed 42, RGB H512×W768, AdamW, LR 6e-5, WD 0.01, batch 2, AMP, augmentation 없음, Train·Validation 입력/GT 식별자, 초기 optimizer 상태, 환경을 기록했다. 최초 초기 상태 파일은 로컬에 없어 독립 해시 검증을 수행하지 않았다. 평가한 체크포인트 파일 20개는 로컬에서 각각 `epochs.csv` 및 `input_metadata.json`의 해시와 대조했다. T04 Map Manifest는 기존 로컬 사본 해시와 일치했다.

Common Evaluator v0.1, 고정 Split, GT Pixel Archive, Region Manifest 및 프로토콜을 동일하게 사용했다. 각각 고정 Validation 84 ID와 Polygon 242 ID가 일치했다. 18개는 새로 평가하고, T01 Epoch 17·20은 확률맵 84개, 입력 메타데이터, 평가 자산, 프로토콜 및 소스 해시를 대조한 뒤 기존 결과를 재사용했다. Threshold 선정 우선순위와 글로벌 Pixel FPR ≤2%를 유지했다.

### 주 비교 · Epoch 20

| 지표 | T01 | T02 | T03 | T04 |
|---|---:|---:|---:|---:|
| Threshold | 0.129 | 0.140 | 0.156 | 0.086 |
| Region Recall | 94.6281% | 95.4545% | 95.0413% | 94.2149% |
| 탐지 / 미탐 | 229 / 13 | 231 / 11 | 230 / 12 | 228 / 14 |
| <5,000 px | 30/42 | 32/42 | 31/42 | 29/42 |
| <1,000 px | 4/12 | 6/12 | 5/12 | 5/12 |
| AUsPRO | 0.897052 | 0.915726 | 0.904830 | 0.905729 |
| sPRO | 95.0765% | 95.9398% | 95.2817% | 94.4660% |
| IoU | 85.3388% | 85.2463% | 85.1719% | 85.4732% |
| Pixel Recall | 94.2895% | 94.1840% | 94.1042% | 94.4279% |
| Precision | 89.9898% | 89.9831% | 89.9731% | 90.0131% |
| Pixel FPR | 1.99777% | 1.99704% | 1.99756% | 1.99554% |

T01 대비 T02·T03·T04의 전체 탐지 변화는 **+2/+1/−1개**이며 소형 탐지 변화도 같다. 소형 Recall 차이는 **+4.7619/+2.3810/−2.3810%p**, 초소형 Recall 차이는 **+16.6667/+8.3333/+8.3333%p**다. AUsPRO 절대 차이는 **+0.018674/+0.007778/+0.008677**이다. 모든 지표의 절대 변화는 로컬 `epoch20_comparison.csv`에 포함했다.

| Epoch 20 세부 구간 | T01 | T02 | T03 | T04 |
|---|---:|---:|---:|---:|
| 1,000–<5,000 px | 26/30 | 26/30 | 26/30 | 24/30 |
| 5,000–<10,000 px | 37/38 | 37/38 | 37/38 | 37/38 |
| ≥10,000 px | 162/162 | 162/162 | 162/162 | 162/162 |
| Glass | 95/100 | 97/100 | 96/100 | 96/100 |
| Hard plastic | 30/32 | 30/32 | 30/32 | 30/32 |
| Metal | 46/46 | 46/46 | 46/46 | 46/46 |
| Soft plastic | 58/64 | 58/64 | 58/64 | 56/64 |

| Epoch 20 그룹별 FPR | T01 | T02 | T03 | T04 |
|---|---:|---:|---:|---:|
| A | 3.01679% | 2.97272% | 3.01625% | 3.04859% |
| B | 0.23445% | 0.21428% | 0.23233% | 0.23092% |
| C | 0.17261% | 0.15022% | 0.21128% | 0.20710% |
| D | 2.33271% | 2.60676% | 2.32004% | 2.14725% |

### 보조 비교 · 공통 후보 5개

각 실험에서 FPR ≤2% 후보에 **<5,000 px 탐지 수 → 전체 탐지 수 → AUsPRO → 더 이른 Epoch** 순으로 선정했다. 이 표는 고정 Epoch 20 주 비교와 별개로 해석한다.

| 실험 | 보조 선정 Epoch | <5,000 px | <1,000 px | 전체 탐지 | AUsPRO | FPR |
|---|---:|---:|---:|---:|---:|---:|
| T01 | 17 | 31/42 | 5/12 | 230/242 | 0.901159 | 1.99761% |
| T02 | 15 | 33/42 | 7/12 | 232/242 | 0.909128 | 1.99993% |
| T03 | 15 | 32/42 | 6/12 | 231/242 | 0.891176 | 1.99706% |
| T04 | 15 | 31/42 | 6/12 | 230/242 | 0.887375 | 1.99942% |

### Region·오탐 분석과 해석

- T01 대비 T02·T03·T04의 **신규 탐지/신규 미탐/공통 미탐**은 각각 **2/0/11**, **1/0/12**, **1/2/12**다. 세 변형 모두 `image000360:p003`(335 px glass)을 신규 탐지했다. T02는 `image000005:p005`(925 px glass)도 회복했다. T04의 신규 미탐은 `image000111:p002`(1,631 px)와 `image000482:p003`(2,017 px), 모두 soft plastic이다.
- Epoch 20에서 FP가 있는 이미지 집합은 네 모델에서 같은 65장이다. Group B는 모두 같은 1/20장 `image000300`이었다. FP 면적은 T01 **18,438 px**, T02 **16,852 px**, T03 **18,271 px**, T04 **18,160 px**다. 기존 Annotation 누락 의심 상태와 GT는 그대로 유지했다. T02는 B의 FP 면적을 줄였으나 D의 FPR은 T01 대비 **+0.27405%p**였다.
- T04는 Epoch 20에서 초소형 탐지 +1, 전체 소형 탐지 −1이다. 보조 선정에서도 소형은 T01과 같고 초소형만 +1이다. 이 결과는 크기 기반 가중치가 소형 전체 Recall을 높였다는 근거로 충분하지 않다. T04의 Epoch 20 IoU와 Pixel Recall은 네 모델 중 가장 높아 지표별 차이를 유지해 보고한다.
- **T02 Focal + Dice를 후속 반복 검증의 우선 후보로 제안한다.** 두 비교에서 소형 탐지가 가장 많았다. 같은 seed에서 나온 소수 Region 차이이며 독립 반복 또는 Test 일반화의 증거는 없다. 후속으로 여러 seed에서 동일 조건을 반복하고, 작은 Region의 대응 결과와 Group D FPR을 확인할 수 있다. 같은 반복에서 T04의 크기 구간별 변화와 soft plastic 미탐을 추적할 수 있다. Loss의 절댓값은 서로 다른 목적함수 간 우열의 근거로 사용하지 않았다.

로컬 결과 경로는 `runs/segformer/rgb_loss_comparison/`이다. 원본 평가, 주·보조 비교 CSV, 크기·재질·그룹별 CSV, 대응 Region과 이미지별 FP CSV, `comparison.json`, Learning Curve·FPR–Region Recall·구간별 비교 그래프 및 신규 탐지·미탐 Overlay 6장을 보존했다. 기존 모델·GT·Annotation·Split·평가기와 기존 평가 결과는 유지했다.
