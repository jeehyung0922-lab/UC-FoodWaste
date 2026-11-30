# SF-RGB-T01 · SegFormer RGB CE + Dice

**상태** 서버에서 20 Epoch 학습 완료. Epoch 17·20의 고정 Validation 평가를 완료했다. 후속 실험의 공통 Epoch와 체크포인트 규칙은 검수 대기다.

## 목적과 실행 조건

기존 CE + Dice의 수렴 추세와 소형 이물질 탐지를 확인해 Loss 비교 대조군을 준비한다. 모델·입력·실험 통제와 후속 Loss별 가설은 [비교 설계](SF-RGB-Loss_Comparison.md)에 있다. 서버 기록은 RTX 5090, Python 3.13.15, PyTorch 2.14.1+cu130, Transformers 4.57.1, batch 2, seed 42, LR 6e-5, AdamW, weight decay 0.01, CUDA AMP다. Git은 `a6475db78390c8b56823c34d255dfecc9ee46bf6` 및 dirty로 기록되어 있다. 초기 가중치 SHA-256은 `4749211e6bc795b6d5e64b513a0b0fb75d4bd724fc323cb07f0a96210b5ef84f`다. 소스의 실제 서버 명령 이력은 확보되지 않았으며 실행 정보는 `run_config.json`과 `epochs.csv`에 근거한다.

로컬에서 보존한 Epoch 체크포인트 20개를 `epochs.csv`의 SHA-256과 대조했다. 평가한 두 확률맵의 체크포인트 해시도 같은 기록과 일치했다. 평가 명령은 로컬 기존 Python으로 `common_evaluator/main.py evaluate`를 실행해 각 `evaluation/epoch_NNN/probabilities/`를 읽고 `validation/epoch_NNN/`에 저장했다.

## 잠정 Validation 결과

R01은 기존 팀원 모델의 RTX 5090 추론 재현 참조다. T01 epoch 17·20과 평가기 버전·소스·프로토콜, 고정 Split, Binary GT·Polygon 픽셀 및 Region Manifest 해시가 일치했다. 세 평가는 글로벌 Pixel FPR ≤2% 조건에서 Region Recall → sPRO → 높은 Threshold 순으로 운용점을 선택했다.

| 지표 | R01 | T01 Epoch 17 | T01 Epoch 20 |
|---|---:|---:|---:|
| Threshold | 0.137 | 0.244 | 0.129 |
| Region Recall | 94.6281% | 95.0413% | 94.6281% |
| 탐지/미탐 | 229/13 | 230/12 | 229/13 |
| <5,000 px Recall | 30/42 | 31/42 | 30/42 |
| <1,000 px Recall | 5/12 | 5/12 | 4/12 |
| AUsPRO | 0.894789 | 0.901159 | 0.897052 |
| sPRO | 95.0675% | 95.3240% | 95.0765% |
| IoU | 85.4443% | 85.1821% | 85.3388% |
| Pixel Recall | 94.4112% | 94.1156% | 94.2895% |
| Precision | 89.9964% | 89.9739% | 89.9898% |
| Pixel FPR | 1.9989% | 1.9976% | 1.9978% |

| 구간 또는 재질 | R01 | T01 Epoch 17 | T01 Epoch 20 |
|---|---:|---:|---:|
| <1,000 px | 5/12 | 5/12 | 4/12 |
| 1,000–<5,000 px | 25/30 | 26/30 | 26/30 |
| 5,000–<10,000 px | 37/38 | 37/38 | 37/38 |
| ≥10,000 px | 162/162 | 162/162 | 162/162 |
| Glass | 95/100 | 96/100 | 95/100 |
| Hard plastic | 30/32 | 30/32 | 30/32 |
| Metal | 46/46 | 46/46 | 46/46 |
| Soft plastic | 58/64 | 58/64 | 58/64 |

## 학습 곡선과 Region 변화

20개 epoch의 Loss와 LR 기록은 유한했다. Train Loss는 0.820032에서 0.143952로 감소했고 최저는 Epoch 20이다. Validation Loss는 0.630482에서 감소해 Epoch 17에 최저 0.376459, Epoch 20에 0.385354였다. 후반 Validation Loss에 변동이 있어 Epoch 17과 20의 차이만으로 지속적인 과적합을 단정하지 않는다. 로그의 Train 시간 합은 1,106.98초, Validation Loss 시간 합은 249.61초다.

Epoch 17→20에서 공동 미탐 12개, 회복 0개, 신규 미탐 1개였다. 신규 미탐은 Group A의 glass `image000360:p003`(335 px)이며 Polygon overlap이 12.54%에서 5.07%로 줄어 공통 탐지 기준 10% 아래로 내려갔다. 두 체크포인트의 각각 선정된 Threshold에서 비교했다. 공통 미탐 ID와 overlap·최대 확률은 `missed_region_changes.csv`에 있다.

## 공통 Epoch 및 체크포인트 규칙 제안

1. 동일 초기 상태와 데이터로 네 Loss의 **학습 예산을 20 Epoch**로 고정한다. Loss별 조기 종료를 사용하면 학습 예산의 차이가 개입하므로 이번 비교에서는 동일 예산을 유지하는 안이다.
2. 현재 확보된 비교 자료를 활용하려면 네 실험 모두 **Epoch 17과 20을 같은 후보로** 사전에 고정한다. 각 후보에 기존 평가기로 Threshold를 선정한 뒤, **5,000 px 미만 탐지 수 → 전체 탐지 수 → AUsPRO → 더 이른 Epoch** 순으로 체크포인트를 선정하는 안을 제안한다. Loss 값은 Loss 종류 간에 선택 기준으로 공유하지 않는다.
3. 이 안에서 현재 T01의 두 후보 중 Epoch 17이 앞선다. 다른 epoch의 공통 평가는 아직 없고, 비교는 단일 seed다. 후보와 규칙은 T01 관측을 바탕으로 한 제안으로 기록하고 T02–T04 실행 전에 승인받는다. 전체 혹은 다른 epoch 구간을 후보에 넣기로 하면 네 실험의 평가 일정을 동일하게 맞춘다.

## 산출물

로컬 `runs/segformer/SF-RGB-T01/`에 원본 `epochs.csv`, `run_config.json`, 체크포인트와 확률맵을 보존한다. `validation/epoch_017/`과 `validation/epoch_020/`은 기존 평가기 원본 출력이다. `analysis_epoch017_020/`에는 비교 CSV·JSON, 크기·재질별 CSV, 미탐 대응 CSV와 Train·Validation Loss 그래프를 저장했다. 신규 학습과 Test 접근은 이번 평가에서 수행하지 않았다.
