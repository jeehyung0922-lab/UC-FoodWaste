# Phase 8 · 모델별 독립 Hyperparameter 탐색

**상태** RTX 5090 학습·Export와 로컬 공통 평가 완료. seed 42, 고정 Validation, 지정 탐색 공간의 잠정 결과다.

## 설계

세 모델에 같은 27개 후보를 제공하고 각 모델에서 따로 선택한다. 작은 Region 탐지가 가장 중요한 성능 기준이다. 가설은 최적 LR·Gamma·기간이 모델마다 다를 수 있다는 것이다. 기존 Controlled Comparison은 그대로 보존한다. Optimized Comparison에는 모델별로 다른 설정이 적용될 수 있으므로 모델 간 차이에 튜닝 효과도 포함된다.

| 조합 | LR | Focal Gamma |
|---|---:|---:|
| H01 | 3e-5 | 1 |
| H02 | 3e-5 | 2 |
| H03 | 3e-5 | 3 |
| H04 | 6e-5 | 1 |
| H05 | 6e-5 | 2 |
| H06 | 6e-5 | 3 |
| H07 | 1e-4 | 1 |
| H08 | 1e-4 | 2 |
| H09 | 1e-4 | 3 |

실행 순서는 Seg(RGB) H01–H09 → Seg(19channel) H01–H09 → S-SSA(19channel) H01–H09다. 각 런은 새 프로세스에서 30 Epoch까지 진행한다. 기존 AdamW LR은 고정이며 warm-up, scheduler, 종료 Epoch 의존 로직 및 early stopping이 없다. 따라서 10·20 Epoch 중간 상태를 같은 초기 상태와 난수 통제 아래 학습 기간 후보로 취급한다. 총 27회·810 학습 Epoch·81개 체크포인트·6,804개 Validation 확률맵이다.

| 모델 | 학습 전 초기 상태 | 기존 Epoch 20 전체 / 소형 / 초소형 · AUsPRO |
|---|---|---|
| Seg(RGB) | `initial_rgb_loss_v1/` | 231 / 32 / 6 · 0.915726 |
| Seg(19channel) | `initial_mm_m01_v1/` | 233 / 33 / 6 · 0.922995 |
| S-SSA(19channel) | `initial_mm_m02_v1/` | 230 / 32 / 7 · 0.911359 |

모델마다 기존 기록의 초기 JSON 및 파일 해시를 검사한다. 매 학습마다 새 Optimizer, GradScaler와 seed 42 DataLoader generator를 생성한다. RGB의 ImageNet 정규화, 19채널의 기존 Train 정규화 Manifest, FP16 학습 Forward, FP32 Loss 및 Validation, AdamW weight decay 0.01, batch 2, 512×768, MiT-B0와 기존 Decoder·S-SSA Stem을 유지한다. Train 374장 및 Validation 84장의 NPZ·Binary GT 지문을 각각 재계산한다. H05 Epoch 20은 기존 동일 LR·Gamma 조건과 비교하기 위한 기준이다. 기존 실행의 dirty 변경분이 남아 있으므로 차이가 발생하면 코드·난수·정밀도·환경 기록을 확인한다.

## 서버 실행 · Windows PowerShell

저장소 루트에서 실행한다. 서버에 팀원 원본 코드, 기존 default 가상환경, Train/Validation 데이터, 세 기준 Run의 `run_config.json`·Epoch 20 체크포인트, M01 Epoch 20 확률맵 샘플(기존 폴더), 세 초기 상태 폴더, `mm_m01_train_normalization.json`이 필요하다. 기준 Run과 초기 상태의 상대 경로는 위 표와 기존 저장소 구조를 따른다.

```powershell
Set-Location 'C:\Users\pepslab\workspace\user4\UC-FoodWaste'
$launch = '.\SegFormer\research\launch_hyperparameter_search.ps1'
$root = 'runs/segformer/hyperparameter_tuning'
& $launch -Action Plan
& $launch -Action Preflight
if ($LASTEXITCODE -ne 0) { throw 'Phase 8 preflight failed' }
Get-ChildItem "$root/preflight" -Filter *.log | Sort-Object LastWriteTime | Select-Object -Last 3 | ForEach-Object { Get-Content -LiteralPath $_.FullName -Tail 12 }
```

`Plan`은 학습·출력 생성 없이 전체 27개 목록과 디스크 견적을 출력한다. `Preflight`는 데이터 지문 대조 후 각 모델에서 H09(LR 1e-4·Gamma 3)로 batch 2 합성 Forward, Loss, AMP Backward와 체크포인트 저장/재로딩을 확인한다. Optimizer step은 수행하지 않는다. `passed.json`은 코드와 탐색 계획 해시에 묶인다.

사전 검증 승인 후 기존 서버 세션에서 다음 한 줄로 시작한다.

```powershell
& $launch -Action Run -Approved
```

서버에서 경로가 다르면 위 모든 명령에 동일한 `-Root`, `-References`, `-NpzDir`, `-Split`, `-Masks`, `-ValMasks`를 전달한다. Python 기본값은 `C:\Users\pepslab\venvs\user4\default\Scripts\python.exe`다.

PowerShell 실행 정책이 `.ps1`을 차단하는 환경에서는 정책을 바꾸지 않고 Python CLI를 직접 실행할 수 있다.

```powershell
$py = 'C:\Users\pepslab\venvs\user4\default\Scripts\python.exe'
$cli = 'SegFormer/research/hyperparameter_search.py'
& $py -B -u $cli plan
& $py -B -u $cli preflight
# 사전 검증 검수 및 승인 이후 실행
& $py -B -u $cli run --approved
& $py -B $cli status
```

### SSH 종료 시험과 예약 작업

Task Scheduler는 현재 사용자·Interactive 로그온·Limited 권한을 사용한다. 사용자 계정에 Task 등록 권한과 활성 콘솔 또는 RDP 로그인 세션이 있어야 할 수 있다. SSH만 접속한 계정으로 동작하는지는 서버 정책에 따라 다르다. 실제 서버에서는 아래 60초 Probe를 먼저 등록하고, 첫 heartbeat를 확인한 뒤 SSH 클라이언트 연결을 닫는다. Windows 계정의 콘솔/RDP 세션은 로그오프하지 않는다. 재접속 후 계속 이어진 기록과 `completed` 행을 확인한다.

```powershell
$probe = & $launch -Action Probe
Get-ScheduledTask -TaskName $probe
Get-ChildItem $root -Filter 'ssh_probe_*.log' | Sort-Object LastWriteTime | Select-Object -Last 1 | ForEach-Object { Get-Content -LiteralPath $_.FullName -Tail 15 }
```

Probe 통과 및 GPU preflight 검수 후 예약 실행은 다음과 같다.

```powershell
$task = & $launch -Action Scheduled -Approved
Get-ScheduledTask -TaskName $task
Get-ScheduledTaskInfo -TaskName $task
```

SSH와 별도의 수명주기를 목표로 예약 실행을 제공한다. 서버 재부팅, Windows 로그오프, 권한·GPU 접근은 별도 제약이다. Probe가 실패하거나 작업 등록이 제한되면 사용 가능한 서버 콘솔/RDP 세션에서 포그라운드 명령으로 실행한다. 서버 정책을 변경할 필요가 없다. [Microsoft Task Scheduler 권한 및 로그온 구성](https://learn.microsoft.com/en-us/powershell/module/scheduledtasks/new-scheduledtaskprincipal?view=windowsserver2025-ps) · [작업 실행 시간과 중복 실행 설정](https://learn.microsoft.com/en-us/powershell/module/scheduledtasks/new-scheduledtasksettingsset?view=windowsserver2025-ps)

### 진행 상황과 실패 복구

```powershell
& $launch -Action Status
Get-Content "$root/execution.json"
Get-ChildItem "$root/launcher_logs" -Filter 'Run_*.log' | Sort-Object LastWriteTime | Select-Object -Last 1 | ForEach-Object { Get-Content -LiteralPath $_.FullName -Tail 30 -Wait }
Get-ChildItem $root -Recurse -Filter 'attempt_*_train.log' | Sort-Object LastWriteTime | Select-Object -Last 1 | ForEach-Object { Get-Content -LiteralPath $_.FullName -Tail 20 -Wait }
```

루트와 GPU worker에 OS 파일 잠금을 사용한다. 런은 `pending → training → trained → exporting → completed` 상태를 기록하고 실패 시 위치·오류·UTC 시각과 로그를 보존한 채 중단한다. 강제 종료 흔적은 마지막 단계로 남을 수 있다. 실행 프로세스가 종료된 뒤 원인을 해결하고 같은 `Run -Approved` 또는 `Scheduled -Approved`를 실행한다. 완료 런은 30개 epoch 기록·3개 체크포인트·3개 Export를 원래 Manifest와 대조하고 건너뛴다. 학습이 완전하면 유효한 Export를 재사용하고 나머지만 새 `export_NNN`에 저장한다. 학습이 중단된 경우 Optimizer·GradScaler·RNG 및 DataLoader 진행 상태를 복원하는 체크포인트가 없으므로 해당 런을 처음부터 새 `attempt_NNN`에서 실행한다. 기존 실패 산출물은 보존한다.

### 디스크

기존 NPY는 1,572,992 bytes/장, 기준 체크포인트 한 묶음은 RGB 14,886,809, Early Fusion 14,988,684, S-SSA 15,383,268 bytes였다. 6,804개 확률맵과 81개 체크포인트, 런별 10% 여유를 산정한 전체 계획은 13,117,086,540 bytes이고 고정 여유 1 GiB를 더하면 약 **13.22 GiB**가 필요하다. 시작 시 남은 런에 대한 여유 공간을 검사한다. 기존 실패본이 차지하는 공간은 실제 파일시스템 여유 공간에 반영된다. 로컬 평가 산출물은 별도다.

## 로컬 평가 및 모델별 선정

서버 완료 후 `search_config.json`, `search_manifest.json`, 각 런의 `status.json` 및 Manifest가 가리키는 `attempt_NNN/` 전체와 관련 로그를 로컬의 같은 상대 경로에 복사한다. 완료 Manifest는 81개 후보·6,804개 맵 해시를 포함한다. 데이터나 체크포인트는 Git에 추가하지 않는다.

```powershell
$py = '.venv/Scripts/python.exe'
$seg = 'runs/segformer'
& $py -B SegFormer/research/evaluate_hyperparameter_search.py `
  --root "$seg/hyperparameter_tuning" --references $seg `
  --assets 'runs/common_evaluation/validation_assets' `
  --out "$seg/hyperparameter_tuning_analysis"
```

공통 평가기는 후보별로 FPR ≤2%에서 기존 Region Recall → sPRO → 높은 Threshold 정책을 적용한다. 후보 순위는 **모델별로** 소형 탐지 수 → 전체 탐지 수 → AUsPRO → 더 이른 Epoch → `abs(log(LR/6e-5))` 최소 → `abs(Gamma−2)` 최소 → 더 이른 H 번호다. 서로 다른 Gamma의 Validation Loss는 순위 기준에서 제외한다. 산출물에는 후보별 평가, 순위 CSV, 최적 설정 JSON, 기준/H05/최적 비교, Heatmap, Learning Curve, FPR–Recall 곡선, 학습 비용·메모리가 포함된다.

후보 선정과 성능 보고에 동일한 Validation을 반복 사용하므로 선택 편향 가능성이 있다. 결과는 seed 42와 지정된 탐색 공간의 잠정 결과다. 반복 seed와 최종 Test는 별도 설계다.
## 실행 및 무결성 검증

서버 종료 기록은 2026-12-02 15:33:29 KST이며 실행 시간은 약 20시간 14분이다. 압축본 SHA-256 `A9144E14904F78564502F70C2B4B928F2D65BFE4117E7BDE47A3F463D75A1B8E`가 서버 보고와 일치했다. 27개 상태와 전체 Manifest, 810개 Epoch 기록, 체크포인트 81개, 확률맵 6,804개의 SHA-256을 대조했다. 모든 후보에서 Validation 84장, 공통 GT·Split·Polygon 242개, 소형 42개 및 초소형 12개, 평가기 소스와 프로토콜이 일치했다. 81개 후보 모두 글로벌 Pixel FPR 2% 이내에서 평가됐다.

서버 Manifest의 후보 필드는 평면 구조였고 로컬 실행기는 중첩 구조를 기대했다. 로컬 실행기의 읽기 경로를 두 형식과 호환되도록 보완하고 동일한 27개 조합을 엄격히 대조했다. 평가 및 순위 규칙은 기존 그대로 사용했다.

## Optimized Comparison

| 모델 | 후보 | LR / Gamma / Epoch | Threshold | 전체 / 소형 / 초소형 탐지 | AUsPRO | IoU | Pixel FPR |
|---|---|---|---:|---:|---:|---:|---:|
| Seg(RGB) | H08 | 1e-4 / 2 / 20 | 0.119 | 232/242 · 33/42 · 7/12 | 0.914121 | 85.2519% | 1.9943% |
| Seg(19channel) Early Fusion | H08 | 1e-4 / 2 / 20 | 0.391 | 237/242 · 37/42 · 8/12 | 0.943854 | 86.4534% | 1.2667% |
| S-SSA(19channel) | H07 | 1e-4 / 1 / 30 | 0.101 | 235/242 · 35/42 · 7/12 | 0.918599 | 87.4588% | 1.9954% |

| 지표 · 기존 → 최적 | Seg(RGB) | Early Fusion | S-SSA |
|---|---:|---:|---:|
| 전체 탐지 | 231 → 232 | 233 → 237 | 230 → 235 |
| 미탐 | 11 → 10 | 9 → 5 | 12 → 7 |
| 전체 Region Recall | 95.45% → 95.87% | 96.28% → 97.93% | 95.04% → 97.11% |
| 소형 Region Recall | 76.19% → 78.57% | 78.57% → 88.10% | 76.19% → 83.33% |
| 초소형 Region Recall | 50.00% → 58.33% | 50.00% → 66.67% | 58.33% → 58.33% |
| AUsPRO | 0.915726 → 0.914121 | 0.922995 → 0.943854 | 0.911359 → 0.918599 |
| sPRO | 95.94% → 96.21% | 96.66% → 97.93% | 95.53% → 97.44% |
| IoU | 85.2463% → 85.2519% | 87.28% → 86.45% | 85.72% → 87.46% |
| Pixel Recall | 94.1840% → 94.1779% | 96.42% → 92.20% | 94.71% → 96.62% |
| Pixel Precision | 89.98% → 89.99% | 90.20% → 93.27% | 90.03% → 90.22% |
| Pixel FPR | 1.9970% → 1.9943% | 1.9947% → 1.2667% | 1.9988% → 1.9954% |

소형 Recall 절대 변화는 각각 +2.38, +9.52, +7.14%p이고 상대 변화는 +3.13%, +12.12%, +9.38%다. Early Fusion은 전체·소형·초소형 탐지와 AUsPRO가 가장 높았다. 같은 후보에서 기존 대비 Pixel Recall이 4.22%p, IoU가 0.83%p 낮아졌고 FPR은 0.73%p 낮아졌다. S-SSA는 선택 후보 중 IoU가 가장 높았고 30 Epoch까지 학습했다. 선택 Epoch까지 순수 Train 시간은 각각 1,101.05 / 1,549.03 / 2,493.21초, 피크 할당은 1,427,898,368 / 1,504,795,648 / 2,063,630,848 bytes였다.

## H05 Epoch 20 비교

| 모델 | 기존 → H05 전체 / 소형 / 초소형 탐지 | 기존 → H05 Threshold | 기존 → H05 AUsPRO | 신규 탐지 / 신규 미탐 |
|---|---|---|---|---:|
| Seg(RGB) | 231/32/6 → 230/31/6 | 0.140 → 0.067 | 0.915726 → 0.916405 | 0 / 1 |
| Early Fusion | 233/33/6 → 233/33/6 | 0.087 → 0.189 | 0.922995 → 0.931099 | 1 / 1 |
| S-SSA | 230/32/7 → 229/30/5 | 0.185 → 0.171 | 0.911359 → 0.908755 | 3 / 4 |

세 모델 모두 체크포인트 SHA-256과 픽셀 혼동행렬이 달랐으며, 기존 확률맵과 SHA-256이 같은 파일은 각각 0/84였다. Early Fusion은 탐지 개수가 같았으나 `image000360:p006`을 새로 탐지하고 `image000482:p003`을 새로 놓쳤다. 초기 상태, 데이터·Split, 정규화, Python·PyTorch·CUDA·Transformers·GPU 및 seed/AMP 설정 기록은 각각 일치했다. H05는 `fe8dbab`, 기존은 각각 `a6475db`, `ee346bc`, `2830286`이고 모든 실행은 dirty로 기록됐다. Phase 8 사전 검증에 기록된 소스 해시는 원본 또는 줄바꿈을 맞춰 로컬 파일과 대조됐다. 과거 dirty 변경분·개별 연산의 결정성·실제 난수 진행 상태까지 확인할 수 없어, 실행 코드 차이와 GPU 연산의 비결정성은 가능한 원인으로 남긴다.

## 탐색 공간 해석

- **Seg(RGB)**는 27–33개 범위였다. Epoch별 평균 소형 탐지는 29.33 → 30.33 → 30.89개였으나 H08은 27 → 33 → 32개였다. LR 6e-5가 평균에서 가장 높았고 Gamma별 평균 차이는 0.22개였다.
- **Early Fusion**은 24–37개 범위였다. Gamma 2의 평균 소형 탐지는 32.67개로 Gamma 1·3의 31.22개보다 높았다. Epoch별 평균은 32.67 → 32.11 → 30.33개였다. LR 1e-4, Epoch 20의 Gamma 1/2/3에서 32/37/33개였고, Epoch 30에서는 28/31/24개로 순위와 차이가 달라졌다.
- **S-SSA**는 17–35개 범위였고 Epoch별 평균은 25.00 → 29.22 → 29.44개였다. Gamma 2가 전체 평균에서 높았고, LR 1e-4·Epoch 30에서는 Gamma 1/2/3 각각 35/32/23개였다. 평균 효과와 특정 LR·Epoch 조합의 효과가 달라 상호작용 가능성이 있다. 단일 seed의 기술 통계로 해석한다.

다음 단계로 모델별 선택 후보와 대응 Controlled 설정을 동결한 뒤 반복 seed에서 소형 Recall의 분산 및 Early Fusion의 Region–Pixel 지표 간 변화가 유지되는지 확인할 수 있다. 동일 Validation에서 탐색과 보고를 수행했으므로 선택 편향이 있을 수 있다. Test 평가는 별도 승인 후 진행한다.

산출물은 `runs/segformer/hyperparameter_tuning_analysis/`에 저장했다. `evaluations/`는 81개 후보의 원본 공통 평가, `summary/`는 모델별 순위·선택 JSON·학습곡선·Heatmap·FPR 곡선, `research_analysis/`는 통합 후보표·절대 및 상대 변화·H05 검증·상호작용 표와 추가 그래프다.
