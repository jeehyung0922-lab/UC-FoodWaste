# Phase 8-B · Multi-seed statistical evaluation

**상태** 구현 및 합성 사전 검증. RTX 5090 사전 검증, 실제 학습 및 Holdout 사용은 사용자 승인 대기다.

## 설계

Phase 8에서 선정한 각 모델의 설정을 고정한다. 주 가설은 고정 Holdout에서 5,000px 미만 Polygon의 탐지율이 모델별로 다르다는 것이다. 연구 비교는 전체 30개 Run과 10개 대응 Seed를 완성한 뒤 수행한다. 최종 Epoch만 사용하며 Seed 42 탐색 결과는 독립적으로 보존한다.

| 모델 | LR | Focal Gamma | 최종 Epoch | 고정 초기 상태 |
|---|---:|---:|---:|---|
| Seg(RGB) | 1e-4 | 2 | 20 | `initial_rgb_loss_v1` |
| Early Fusion | 1e-4 | 2 | 20 | `initial_mm_m01_v1` |
| S-SSA | 1e-4 | 1 | 30 | `initial_mm_m02_v1` |

Seed 43–52마다 RGB → Early Fusion → S-SSA로 순차 실행한다. 총 30회·700 Epoch·최종 체크포인트 30개·Validation/Holdout 확률맵 각각 2,520개다. 기존 AdamW, batch 2, weight decay 0.01, 512×768, Focal + foreground Dice, 정규화, AMP와 FP32 Loss/Validation을 재사용한다. Scheduler, 증강 및 Early Stopping은 기존 설정을 유지한다.

학습 전 초기 파일과 Train/Validation 데이터 지문을 기준 실험 기록과 대조한다. 매 Run의 Python·NumPy·PyTorch CPU/CUDA RNG와 독립 DataLoader generator를 해당 Seed로 초기화한다. `num_workers=0`을 유지해 worker RNG 초기화가 필요하지 않다. 실제 샘플 읽기 순서를 Epoch마다 해시하고 동일 Seed의 세 모델에서 공통 20 Epoch의 해시가 일치해야 Freeze에 진입한다. Optimizer와 AMP Scaler는 매 Run 새로 만든다. 기존 cuDNN benchmark 설정을 재사용하고 deterministic algorithms, cuDNN deterministic 및 benchmark의 실제 상태를 기록한다.

## Split과 Freeze

Train 374장은 학습과 기존 정규화 검증용이다. Validation 84장과 Common Evaluator v0.1의 GT·Polygon 242개는 각 Run의 Threshold 선정에 사용한다. 글로벌 Pixel FPR ≤2%에서 기존 전체 Region Recall → sPRO → 높은 Threshold 순서를 적용한다. 대표 모델은 Validation 평균 소형 Recall → 평균 전체 Recall → 평균 AUsPRO 순으로 선택한다. 세 값이 모두 같으면 실행 모델 순서(RGB, Early Fusion, S-SSA)를 사용한다. Holdout은 대표 모델을 포함한 동결된 30개 Run 모두에서 기술통계와 사전 정의 비교에 사용한다.

모든 Validation Run의 검증 및 샘플 순서 일치 이후 `frozen_manifest.json`과 `freeze_seal.json`을 기록한다. Freeze는 각 Run의 체크포인트·입력 명세·Validation 평가와 Threshold, 환경·코드·Split·프로토콜 및 통계 계획 해시를 포함한다. Holdout 단계는 승인 옵션, Freeze 해시 및 동결된 파일의 검증이 끝난 뒤에만 Test NPZ·GT와 Annotation을 읽는다. Holdout에선 동결된 Run별 Threshold를 그대로 적용하고 실제 FPR을 기록한다. AUsPRO와 FPR–Recall 곡선은 기술 분석으로만 사용한다. Holdout 전용 어댑터는 Common Evaluator의 Polygon rasterization과 계산 함수를 재사용하며, Test의 실제 분모를 사용한다.

## 사전 등록 통계 규칙

- Primary Metric은 Small Region Recall(<5,000px)이다. Seed가 분석 단위이며 모델마다 10개 모두 필요하다. 기타 지표는 기술통계 중심이다. 평균, 표본 SD(ddof=1), 중앙값·범위·SE, 개별 95% Student t CI(df=9)를 Validation과 Holdout에서 따로 계산한다.
- Early Fusion−RGB, S-SSA−RGB, Early Fusion−S-SSA를 같은 Seed끼리 대응한다. 양측 대응 t-test와 split별 세 비교 Holm 보정을 적용한다. Holdout을 확인 분석으로, Validation 검정을 탐색 분석으로 보고한다. 개별 CI에는 다중 비교 보정을 적용하지 않는다. 효과 크기는 평균 %p 차이와 signed Cohen dz 및 절댓값으로 보고한다.
- 대응 차이의 Q-Q, Shapiro–Wilk 및 1.5 IQR 기준 표시를 확인한다. n=10의 정규성 검정은 검정력이 낮으며 진단으로 주 분석법을 바꾸지 않는다. 보조 검정은 1,024개 양측 sign-flip 열거이며 귀무 아래 차이의 대칭성 또는 교환 가능성을 가정한다. SD=0의 t, p, dz와 Shapiro는 미정의로 남긴다. 유의수준은 0.05다.
- n=10은 시간 제약에 따라 정했다. 신뢰구간은 고정 데이터와 고정 초기 상태에서의 학습 변동성을 다룬다. Test 이미지 표본 변동성과 센서·아키텍처의 독립 효과는 이 설계에서 추정할 수 없다. Controlled 설정을 반복 학습하지 않아 튜닝 효과의 Seed 간 일관성도 별도 실험이 필요하다.

## 서버 준비

1. 기존 서버 default 환경의 Python 3.13.15, PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.57.1와 RTX 5090을 사용한다. SciPy(대응 검정·CI), NumPy, Pillow, Matplotlib, safetensors가 필요하다. 실제 버전은 `experiment_config.json`과 각 Run에 기록된다. 서버에 누락된 패키지가 있으면 설치 권한과 버전을 사용자 검수 후 별도로 확정한다. 로컬 검증은 기존 .venv의 SciPy 1.18.1을 사용했다.
2. 로컬 `C:\Users\user\repos\UC-FoodWaste\runs\common_evaluation\validation_assets\`의 `asset_manifest.json`, `region_manifest.json`, `validation_pixels.npz` 세 파일을 권한이 있는 서버의 `C:\Users\pepslab\workspace\user4\UC-FoodWaste\runs\common_evaluation\validation_assets\`에 같은 파일명으로 복사한다. VS Code Remote SSH에서 대상 폴더를 만든 뒤 세 파일을 전송할 수 있다. 타 팀원 또는 공개 Git에 이 자산을 배포하려면 별도 권한을 확인한다.
3. 폴더를 새로 구성해야 하는 경우 로컬에서 승인된 Validation Binary PNG 폴더와 동일 Team `Processed_Annotations.csv`를 사용한다. 기존 자산을 변경하지 않도록 새 경로에 만들고 검증한다.

```powershell
$py = '.venv/Scripts/python.exe'
& $py -B common_evaluator/main.py build-assets `
  --split SegFormer/data_split.csv --masks data/data_processed/masks `
  --polygons 'C:/path/to/Processed_Annotations.csv' --out runs/common_evaluation/validation_assets_rebuilt
Get-ChildItem runs/common_evaluation/validation_assets -File | Get-FileHash -Algorithm SHA256
```

기존 팩을 복사한 경우 서버에서 다음 SHA-256과 대조한다. 새로 구축한 팩은 압축 바이트 해시가 달라질 수 있으며 Preflight에서 공식 픽셀·Region 콘텐츠를 검증한다.

| 기존 파일 | SHA-256 |
|---|---|
| `asset_manifest.json` | `6e7d767e34dd0bc6a6b8d410dd7b71aa21f5d9cfb1700d7225babaae7112846b` |
| `region_manifest.json` | `08a9c70733fa4f7f520bcd92cbf9efa88f244d4d81ab3bb0253f770f155f6291` |
| `validation_pixels.npz` | `138a7743246251d953d8d00396521498e92d6839dcfbbab382566e0fd9dad608` |

서버 기본 Train/Validation 입력은 `data/multimodal/images`(NPZ)와 `data/data_processed/masks`(Binary PNG)다. `runs/segformer/`에 기준 Run의 `run_config.json` 세 개, 모델별 초기 상태, `mm_m01_train_normalization.json`을 유지한다. 승인 뒤 사용할 Holdout 이미지 NPZ·Binary PNG 경로와 원본 Polygon CSV는 승인 명령에서 별도로 전달한다. Holdout 자산은 승인 뒤 지정한 원본에서 생성한다. `Processed_Annotations.csv`는 Validation 팩의 출처 해시와 같아야 한다. 실제 Holdout 경로와 파일 내용은 이번 구현에서 확인하지 않았다.

## PowerShell 실행

```powershell
Set-Location 'C:\Users\pepslab\workspace\user4\UC-FoodWaste'
$launch = '.\SegFormer\research\launch_multiseed.ps1'
$root = 'runs/segformer/multiseed'
& $launch -Action Plan
& $launch -Action Preflight
if ($LASTEXITCODE -ne 0) { throw 'Multi-seed preflight failed' }
Get-ChildItem "$root/preflight" -Filter *.log | ForEach-Object { Get-Content -LiteralPath $_.FullName -Tail 10 }
# GPU Smoke 및 학습 승인 후 실행
& $launch -Action Run -Approved
```

사전에 Holdout까지 명시 승인했다면 아래 한 명령으로 이어서 실행된다. 각 경로는 서버의 실제 승인된 입력 폴더 및 CSV로 지정한다.

```powershell
& $launch -Action Run -Approved -TestApproved `
  -TestNpz 'C:/path/to/holdout_npz' `
  -TestMasks 'C:/path/to/holdout_binary_png' `
  -TestAnnotations 'C:/path/to/Processed_Annotations.csv'
```

Validation까지만 수행한 경우에도 같은 명령으로 재실행하면 검증된 학습·Export가 재사용된다. PowerShell 정책으로 스크립트 실행이 제한되면 저장소 루트에서 기존 Python으로 직접 실행한다.

```powershell
$py = 'C:\Users\pepslab\venvs\user4\default\Scripts\python.exe'
$cli = 'SegFormer/research/multiseed.py'
& $py -B -u $cli plan
& $py -B -u $cli preflight
# 승인 후
& $py -B -u $cli run --approved
& $py -B $cli status
# 별도 Holdout 승인 후 위 run에 --test-approved --test-npz PATH --test-masks PATH --test-annotations CSV 추가
```

## 모니터링·복구 및 비용

```powershell
& $launch -Action Status
Get-Content "$root/execution.json"
Get-ChildItem "$root/launcher_logs" -Filter 'Run_*.log' | Sort-Object LastWriteTime | Select-Object -Last 1 | ForEach-Object { Get-Content -LiteralPath $_.FullName -Tail 30 -Wait }
Get-ChildItem $root -Recurse -Filter 'train_*.log' | Sort-Object LastWriteTime | Select-Object -Last 1 | ForEach-Object { Get-Content -LiteralPath $_.FullName -Tail 20 -Wait }
```

실패 원인을 해결하고 같은 실행 명령을 사용한다. 정확한 학습 Resume 상태가 없으므로 불완전한 학습만 새 Attempt에서 처음부터 실행한다. 학습이 끝났으면 체크포인트를 재검증하고 미완료 Export만 이어간다. 이전 실패 로그와 완성된 결과는 보존한다. GPU worker와 전체 Run에 별도 OS Lock을 유지한다. 런처는 foreground이므로 장시간 실행은 지속 가능한 서버 콘솔/RDP에서 사용하는 편이 적합하다. 서버 SSH 종료 지속성은 이번 런처에서 검증하지 않았다.

기존 NPY 실측 크기(1,572,992 bytes)에 5,040장을 곱하면 약 7.38 GiB다. 체크포인트 30개 약 0.42 GiB에 평가·로그·작업 여유를 더해 신규 실행 전 10 GiB를 검사한다. 재실행은 미완료 작업에 필요한 여유 공간을 다시 확인한다. Phase 8의 810 Epoch와 약 20시간 14분을 기준으로 700 Epoch의 학습·Export·평가에 약 **18–20시간**을 예상한다. 서버 I/O와 GPU 상태에 따라 달라진다.

통계 결과만 다운로드하려면 `frozen_manifest.json`, `freeze_seal.json`, `statistical_plan.json`, `execution.json`, `validation_analysis/`와 `statistical_analysis/`를 가져온다. 후자의 `figures/`에 PNG/PDF, 루트에 통계 CSV·JSON과 `multiseed_report.md`가 생성된다. Holdout 실행 승인 전에는 `validation_analysis/`까지만 생성한다. PDF native backend를 사용할 수 없으면 검증된 PNG를 래스터 PDF로 저장한다. 결과는 Git에 넣지 않는다.

## 서버 실행 전 평가 일치 검증

다음 명령은 기존 Phase 8의 RGB H08/E20, Early Fusion H08/E20, S-SSA H07/E30 확률맵만 사용한다. GPU 추론과 학습은 필요 없다. 두 호스트에 Phase 8 완료 Manifest, 검색 설정, 지정 후보의 확률맵·입력 메타데이터, 위 Validation 팩과 동일한 Common Evaluator 소스가 있어야 한다. 복사한 팩의 SHA-256은 위 표와 대조한다.

서버 저장소 루트에서 실행한다.

```powershell
Set-Location 'C:\Users\pepslab\workspace\user4\UC-FoodWaste'
$py = 'C:\Users\pepslab\venvs\user4\default\Scripts\python.exe'
& $py -c "import numpy, scipy, PIL, matplotlib, torch, transformers, safetensors; print(numpy.__version__, scipy.__version__, PIL.__version__, matplotlib.__version__, torch.__version__, torch.version.cuda, transformers.__version__, safetensors.__version__); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
& $py -B SegFormer/research/check_evaluator_parity.py `
  --phase8 runs/segformer/hyperparameter_tuning --assets runs/common_evaluation/validation_assets `
  --out runs/segformer/multiseed_preflight/server_parity.json
if ($LASTEXITCODE -ne 0) { throw 'Server evaluator parity check failed' }
```

`server_parity.json`만 로컬의 동일 상대 경로로 다운로드한 뒤 로컬 저장소 루트에서 실행한다.

```powershell
Set-Location 'C:\Users\user\repos\UC-FoodWaste'
$py = '.venv/Scripts/python.exe'
& $py -B SegFormer/research/check_evaluator_parity.py `
  --phase8 runs/segformer/hyperparameter_tuning --assets runs/common_evaluation/validation_assets `
  --against runs/segformer/multiseed_preflight/server_parity.json `
  --out runs/segformer/multiseed_preflight/local_parity.json
if ($LASTEXITCODE -ne 0) { throw 'Server and local evaluator results differ' }
```

동일한 코드·프로토콜·자산·입력 메타데이터·확률맵 SHA를 비교한다. Threshold, TP/FP/FN/TN, 탐지 수와 크기별 탐지 수는 정확히 일치해야 한다. AUsPRO 등 부동소수점 지표는 0–1 단위에서 절대 허용오차 `1e-12`를 적용한다. 각 실행에서 Common Evaluator가 고른 Threshold를 Holdout 어댑터에도 그대로 넣어 Polygon ID별 탐지·overlap 픽셀·면적과 지표를 대조한다. 로컬 재실행 두 번은 통과했으며 서버 대조는 미실행이다.

평가기 소스 해시는 파일 바이트를 비교한다. Git 체크아웃의 CRLF/LF 차이로 해시가 다르면 양쪽에서 실제 사용한 파일을 확인하고, 같은 릴리스의 동일 바이트를 준비한 다음 새 출력 파일로 다시 실행한다. 해시 검증을 건너뛰지 않는다.

### Holdout 입력 경로 확인 범위

기존 문서와 실행 코드가 지정하는 `data/multimodal/images`와 `data/data_processed/masks`는 Train/Validation 경로다. 기록으로 확인되는 Holdout NPZ·PNG의 서버 경로는 없다. 사용자 또는 서버 관리자의 데이터 인벤토리·전송 기록에서 세 경로를 확인하고, 확인된 값을 앞 절의 승인 명령에 전달한다. 승인 전에는 실제 Holdout 폴더를 열거나 이미지·주석 파일을 검사하지 않는다. 승인 후 실행기가 고정 Split의 Test ID 84개, NPZ/PNG 이름, 주석 CSV 출처 해시를 검증한다.

### Phase 8 실측 기반 시간 견적

같은 LR·Gamma의 Phase 8 로그에서 RGB/Early Fusion은 Epoch 1–20, S-SSA는 Epoch 1–30의 Train 및 Epoch별 Validation 시간을 합산했다.

| 모델 | 1회 Train / Epoch별 Validation | 10회 합계 |
|---|---:|---:|
| RGB H08 | 1,101.05 / 250.60 s | 3.75 h |
| Early Fusion H08 | 1,549.03 / 338.83 s | 5.24 h |
| S-SSA H07 | 2,493.21 / 498.08 s | 8.31 h |

합계 **17.31시간**이다. Phase 8의 세 기준 런에서 초기화·체크포인트 저장·Export 등을 포함한 나머지 시간은 런당 약 69–91초로, 동일 오버헤드를 30회에 적용하면 약 0.69시간이다. Phase 8은 런마다 세 번 Export했고 Phase 8-B는 Validation 한 번과 승인된 Holdout 한 번을 수행한다. 데이터 확인, 공통 평가, 통계 및 I/O 시간을 포함해 **18–20시간**을 계획치로 사용하며 서버 실측은 Preflight 이후에 확인한다.

각 Attempt는 모든 Epoch의 CSV와 최종 체크포인트를 보존한다. Validation 및 승인된 Holdout의 FP32 NPY, 각 평가 결과, 통계 및 그림은 단계별 하위 폴더에 저장한다. 소용량 결과만 먼저 받으려면 위에 명시한 동결·통계 파일과 분석 폴더를 복사한다.
