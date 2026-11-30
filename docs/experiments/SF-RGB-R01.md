# SF-RGB-R01 · 기존 SegFormer-B0 RGB 추론 재현

**상태** Validation 지표 수준 재현 검증 완료. SegFormer-B0 RGB를 후속 연구 기준 모델로 사용한다. 이 실험은 기존 체크포인트의 추론 재현이며 재학습은 수행하지 않았다.

## 목적, 연구 질문, 가설

기존 RGB 체크포인트와 실제 제출 입력을 사용했을 때 RTX 5090 FP32 추론에서 팀원 CPU FP32 Validation 결과를 얼마나 재현하는지 확인한다. 체크포인트·입력·전처리·평가 프로토콜이 같으면 유사한 결과를 기대한다. 기기와 라이브러리에 따른 수치 차이는 가설이며, 관측 전 차이의 원인으로 확정하지 않는다.

## 변경·통제 변수

- 변경 후보는 실행 기기와 런타임이다. 후보 환경은 Python 3.13.15 x64, Torch 2.9.1+cu128, Transformers 4.57.1이다.
- 동일 checkpoint SHA-256, 팀원 실제 Validation packed NPZ 84장, Split, RGB `[2,1,0]`/divisor 1/ImageNet 정규화 및 FP32 eval mode를 사용한다. 기존 YOLO용 JPG·PNG는 동일성이 확인될 때까지 대체하지 않는다.
- Common Evaluator v0.1, GT·Polygon·Split 해시, Contaminant 채널 1, H512×W768, 글로벌 FPR ≤2%의 기존 재선정 규칙을 유지한다. 합성 입력과 단일 실이미지 진단에서도 모델 설정과 Split은 그대로 둔다.
- 팀원이 제출 확률맵을 생성한 실제 배치 크기와 환경을 확보해 기록한다. 기존 학습 seed 42와 20 epochs는 체크포인트 출처 정보다.

## 기준과 성공 판단

원본 기준 요약과 해시는 [SegFormer 원본 기록](../../SegFormer/OVERVIEW.md)에 있다. 팀원 비교 기준은 Threshold 0.137, 229/242 Region, TP 4,989,415, FP 554,599, FN 295,352, TN 27,190,778이다.

| 판정 | 사전 기준 |
|---|---|
| 선행 조건 | 체크포인트·입력·Split·평가 자산·프로토콜 동일성, 84개 ID와 확률맵 계약 확인 |
| 완전 재현 | 기존 Threshold 0.137에서 혼동행렬과 탐지 Region ID가 모두 일치 |
| 근접 재현 후보 | 같은 비교 조건에서 탐지 수 차이 ≤1개, Pixel Recall·Precision·Dice·IoU·Pixel FPR·Region Recall·sPRO 차이 각각 ≤0.5%p, AUsPRO 차이 ≤0.005 |
| 근접 재현 승인 | 차이 원인 및 탐지 ID 변경을 기록하고 사용자 검수 후 확정 |

기존 Threshold 0.137의 혼동행렬과 집계는 sweep의 해당 행에서 읽는다. 기본 평가 CSV의 Region별 탐지 여부는 재선정 Threshold 기준이므로, 재선정값이 0.137과 다를 때 고정 Threshold의 Region ID 검증은 별도의 승인된 진단이 필요하다. 그 진단은 원본 평가 프로토콜의 탐지 규칙을 재사용한다. AUsPRO는 곡선 전체 지표다. 재선정 결과에서는 FPR ≤2%를 별도로 확인하고 고정 0.137의 FPR 초과 여부도 보고한다.

## 다음 실행 순서와 기록

1. [독립 실행 안내](../../SegFormer/README.md)에 따라 환경 생성 및 패키지 검사, 실제 CUDA 연산을 확인한다.
2. 해시 일치 체크포인트를 엄격 로딩한다. 합성 입력의 실제 Shape·dtype·유한값을 확인한 다음 Validation 1장으로 입력 정렬을 확인한다.
3. 확인을 마친 뒤 84장을 새 `runs/segformer/SF-RGB-R01/` 또는 승인된 외부 결과 경로로 내보낸다. 체크포인트를 갱신하지 않는다.
4. Common Evaluator에서 평가하고 고정·재선정 Threshold를 나란히 비교한다. 차이가 생기면 원본 RGB 배열, CPU/GPU FP32, 라이브러리와 batch 차이를 확인한다.
5. 실행 당시 Git SHA·working tree 상태, 환경, 입력·GT·가중치·확률맵 해시, 명령, 결과·오류 사례를 문서화한다. 기존 기준 결과는 보존한다.

## 재현 결과와 판정

서버 실행 기록은 RTX 5090, Python 3.13.15, PyTorch 2.9.1+cu128, Transformers 4.57.1, FP32 추론, 3,714,658개 파라미터다. 환경은 제공된 서버 실행 정보이며 이번 분석은 로컬 평가 CSV·JSON·Manifest 및 확률맵을 검증했다. 서버 출력 경로는 `runs/segformer/SF-RGB-R01/probabilities/`이다. 로컬에서는 기존 `runs/probabilities/`와 GUI 결과를 보존하고 동일 실험 경로의 `probabilities/`, `evaluation/`, `error_analysis/`에 검증 사본과 분석을 정리했다.

| 지표 | 팀원 CPU FP32 | RTX 5090 재현 |
|---|---:|---:|
| Threshold | 0.137 | 0.137 |
| Region Recall | 94.6281% | 94.6281% |
| IoU | 85.4445% | 85.4443% |
| Pixel Recall | 94.4113% | 94.4112% |
| Pixel Precision | 89.9964% | 89.9964% |
| Pixel FPR | 1.9989% | 1.9989% |
| sPRO | 95.0675% | 95.0675% |
| AUsPRO | 0.894787 | 0.894789 |

- 체크포인트, 고정 Split, GT 픽셀 및 Polygon Manifest 해시가 일치했다. 프로토콜과 평가기 소스 7개는 배포 ZIP과 로컬 사본의 원시 해시가 각각 두 결과에 일치했으며, CRLF를 LF로 통일하면 내용이 모두 같다.
- 확률맵 84개는 재현 Manifest의 SHA-256과 일치한다. 현재 맵에서 이미지별 혼동행렬과 Region overlap·탐지 여부를 다시 계산해 평가 CSV와 대조했다. 기존 고정 Threshold와 새로 선정된 Threshold가 모두 0.137이므로 양 평가의 운용점이 같다.
- 229개 탐지 Region ID는 동일하다. Region 17개의 overlap 픽셀 수가 달랐고 혼동행렬 차이(재현 − 기존)는 **TP −5, FP +4, FN +5, TN −4**다. 사전 근접 재현 허용 편차 이내이며 혼동행렬 완전 일치 기준에는 미달한다. 기존 Manifest와 재현 Manifest의 확률맵 파일 해시는 84개 모두 다르다. 팀원 배열 원본이 없어 픽셀별 차이의 크기와 원인은 미확인이다. 두 실행에서 사용한 NPZ 파일의 개별 해시도 직접 비교하지 못했다.

## Validation Error Analysis

| Polygon 면적 | 탐지/전체 | Region Recall |
|---|---:|---:|
| <1,000 px | 5/12 | 41.67% |
| 1,000–<5,000 px | 25/30 | 83.33% |
| 5,000–<10,000 px | 37/38 | 97.37% |
| 10,000–<25,000 px | 109/109 | 100% |
| ≥25,000 px | 53/53 | 100% |

재질별 탐지는 soft plastic 58/64, hard plastic 30/32, glass 95/100, metal 46/46이다. 미탐 13개 중 **12개가 5,000 px 미만**이며 면적 중앙값은 **861 px**다. Group A 11개, D 2개였고, 재질은 soft plastic 6개, glass 5개, hard plastic 2개다. 미탐 11개의 overlap은 0이며 이 영역의 최대 확률은 모두 0.137 미만이었다. 미탐 13개의 최대 확률 중앙값은 **0.00551**이다. 예외인 `image000364:p002`는 최대 확률 0.1674, overlap 1.16%였고, `image000006:p003`은 최대 0.9944, overlap 9.47%로 탐지 기준 10%에 미달했다.

| 그룹 | 탐지/전체 Region | Pixel Recall | IoU | Pixel FPR |
|---|---:|---:|---:|---:|
| A | 208/219 | 94.24% | 85.09% | 3.0724% |
| B | 미정의 (양성 없음) | 미정의 | 0.00% | 0.2596% |
| C | 4/4 | 94.57% | 90.92% | 0.1808% |
| D | 17/19 | 95.29% | 88.82% | 1.9994% |

Group B의 오탐 1/20장은 `image000300`이다. GT는 전부 배경이며 FP 20,413 px, 이미지 FPR 5.19%, FP 픽셀 확률 중앙값 0.99856이었다. 후속 검토에서 **Annotation 누락 의심 사례**로 기록했다. Group A `image000002`는 FP가 가장 많았다(23,627 px). 전역 FPR 제한은 그룹별 FPR 제한으로 해석하지 않는다. C·D는 표본 수가 적다.

### Annotation 누락 의심 · image000300

- Threshold 0.137의 예측 20,413 px는 8연결 성분 1개다. RGB 위에 윤곽을 겹쳐보면 라벨이 붙은 투명한 병 형태의 몸통과 목을 대체로 따라간다. 윤곽 일부는 주변 배경도 포함한다. 병 자체의 독립 마스크가 없어 실제 물체와의 IoU는 산출하지 않았다.
- 원본 `Processed_Annotations.csv`의 ID 300 행은 `Image000300.npy,1536,1024,[]`로 Polygon이 비어 있고, 고정 Split은 `B / Clean / has_contaminant=0 / val`로 기록한다. resize 전 프로젝트의 H1024×W1536 마스크, H512×W768 준비 마스크, 공통 평가기 GT의 전경 픽셀 수가 모두 0이다. 따라서 보존된 입력보다 뒤에 수행된 이진화·resize·Polygon rasterization에서 병 주석이 유실됐다는 근거는 없다. 프로젝트 PNG 생성 이전의 원본 마스크나 라벨링 판단은 확인되지 않았다. 로컬 NPZ에는 `image`만 있어 원본 다중 클래스 마스크를 대조할 수 없다.
- 공식 결과에서 이 사례는 전체 FP 554,603 px 중 **3.6807%**다. 전체 음성 픽셀 27,745,377개를 기준으로 FPR에 **0.07357%p**를 기여한다. 원인 파악용으로 Threshold를 고정하고 해당 이미지 전체를 분자·분모에서 제외하면 FPR은 **1.9530%**로, 기존 **1.9989%**보다 **0.04589%p** 낮다. 공식 결과는 그대로 유지한다.
- 로컬 `error_analysis/image000300_annotation_review.png`에 윤곽 오버레이, `image000300_annotation_review.json`에 마스크와 FPR 점검 근거를 보존했다. 주석 정책상 의도적으로 제외된 물체인지 확인이 필요하다.

로컬 `error_analysis/`에 미탐 13개별 면적·재질·확률 분위수, 이미지별 FP, 크기·재질·그룹 집계 CSV, RGB–GT–Probability–Prediction 및 오차 패널 4장을 저장했다. 사례 RGB는 멀티센서 NPZ에서 추출했고 확률맵은 실제 재현 출력이다. 파란 사각형은 해당 Polygon의 바운딩 박스다.

### Annotation Quality Audit · Phase 1 종료

사용자가 Validation Group B 20장 전체의 RGB를 육안 검수했다. 최종 집계는 **명확한 누락 의심 1장, 추가 조치 불필요 19장**이다.

| 대상 | 사용자 검수 결과 | 최종 판정 |
|---|---|---|
| `image000300` | Yes. 오른쪽 상단의 투명한 병 주석 누락 강력 의심 | 명확한 누락 의심 |
| `image000309` | No. 아보카도 표면의 제품 스티커는 이번 검수의 별도 수정 대상으로 취급하지 않음 | 추가 조치 불필요 |
| `image000261`, `image000267`, `image000308` | Annotation 수정의 충분한 근거가 없음 | 추가 조치 불필요 |
| 나머지 15장 | 명확한 이물질 미관찰 | 추가 조치 불필요 |

판정은 로컬 `runs/segformer/SF-RGB-R01/annotation_audit/phase01/review.csv`에 기록했다. 이물질 존재 여부가 별도로 명시되지 않은 3장은 해당 칸을 비워 사용자 판단을 보존했다. 집계 범위는 Validation Group B 20장으로 한정하며 전체 데이터셋의 주석 오류율로 일반화하지 않는다. 기존 GT, Annotation, 평가 프로토콜 및 공식 성능 지표를 유지했다.

### 후속 실험 후보와 검증 가설

별도로 Train 사전 분석과 Annotation 범위 차이 조사를 종료했다. 추가 Annotation 조사·수정 없이 기존 평가 프로토콜을 유지하며, SegFormer RGB의 Loss 비교를 설계했다. 통합 서버 default 환경의 Validation 추론은 84/84 완료로 보고됐고, 아래 기존 재현 결과와의 수치 일치는 확인되지 않았다. [SF-RGB-T01–T04 설계](SF-RGB-Loss_Comparison.md)

1. **소형 영역 신호 부족** — 0 overlap의 낮은 최대 확률과 가는 영역의 미탐이 특징이다. 크기와 종횡비를 기준으로 재질 효과를 통제한 뒤, 국소 확대 또는 소형 표본 학습 강화가 같은 전역 FPR에서 소형 Recall을 높이는지 비교할 수 있다.
2. **일부 영역의 커버리지 부족** — 높은 최대 확률에도 10%를 넘지 못한 두 사례에서 확률 위치와 Polygon 경계를 먼저 확인한다. 모델의 공간 해상도나 센서 정보가 실제 커버리지를 개선하는지 별도 후보로 둔다.
3. **고신뢰 Clean 오탐** — `image000300`과 같은 사례는 Threshold를 조금 올리는 방법으로 해결되기 어렵다. 주석과 실제 물체를 독립 확인한 다음, 정상 물체 혼동이 반복되면 MSI·Thermal 추가가 오탐과 소형 미탐을 함께 줄이는지 고정 Split에서 검증할 수 있다.

후속 방법은 검수 후 선택한다. YOLO26s-sem·DeepLabV3+는 초기 비교 기록으로 보존한다. 기존 JPG와 packed NPZ 입력·정규화 차이로 초기 비교에서 모델 구조의 독립 효과는 분리할 수 없다. Test에는 접근하지 않았다.
