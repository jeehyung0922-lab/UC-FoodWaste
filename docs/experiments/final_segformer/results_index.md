# 최종 분석 재현

- [최종 연구 보고서](final_research_report.md) · [실험 방법론](experimental_methodology.md) · [통계 검정](statistical_analysis_report.md)
- [S-SSA Seed 44](sssa_seed44_analysis.md) · [기여와 한계 및 후속 연구](contributions_and_limitations.md)
- [Early Fusion 정성 분석](early_fusion_cases.md) · [검증 기록](verification_report.md)

## 실행

저장소 루트에서 실행한다. 확인한 로컬 환경은 Python 3.12.10, NumPy 2.5.3, SciPy 1.18.1, Matplotlib 3.11.2, Pillow 13.0.0이다. GPU 및 모델 로딩 없이 저장된 결과를 CPU에서 분석한다. 통합 명령이 통계와 그림 모듈을 호출하며, 나머지 세 명령은 각각 정성 분석을 실행한다.

```powershell
$py = '.venv/Scripts/python.exe'
& $py -B -m SegFormer.research.final_analysis.integrate
& $py -B -m SegFormer.research.final_analysis.ef_error_analysis.analyze
& $py -B -m SegFormer.research.final_analysis.fusion_only_followup.analyze
& $py -B -m SegFormer.research.final_analysis.qualitative_extended.analyze
```

재현 산출물은 `runs/segformer/final_research_reproduction/`에 저장한다. 각 명령은 자기 출력 폴더가 이미 존재하면 중단하므로 다시 실행하려면 그 재현 출력만 별도 위치에 보존한다. 최초 분석과 정성 패널은 `runs/segformer/final_research_analysis/`에 보존한다.

## 별도 확보가 필요한 입력

아래 입력은 접근 권한이 있는 연구 참여자가 보존본으로 준비한다.

| 경로 | 필요한 입력 |
|---|---|
| `runs/segformer/backup_20261203_135625/` | `inventory.json`과 `verified/` 원본. Phase 8-B의 per-seed 집계, Freeze·Seal, 평가 자산, 평가 JSON, Epoch 기록 및 확률맵과 Phase 9의 원시 CUDA 타이밍·요약 |
| `runs/segformer/` | `SF-RGB-R01/evaluation/`, `SF-RGB-T01/`~`SF-RGB-T04/`, `SF-MM-M01/`, `SF-MM-M02/`, `rgb_loss_comparison/`, `multimodal_comparison/`, `sssa_comparison/`, `modality_comparison/`, `hyperparameter_tuning_analysis/`의 기존 소규모 집계·메타데이터 |
| `runs/common_evaluation/team_results/comparison_v01/` | 팀원 비교의 `model_comparison.csv` |
| `data/multimodal/test_images/` | 정성 패널이 참조하는 Holdout packed NPZ. 기존 Export 지문과 일치하는 원본 |

이 분석은 이미 생성된 확률맵으로 실행한다. 학습이나 추론까지 재현하려면 공개 권한이 확인되지 않은 팀원 원본 `SegFormer/segformer.py`, `SegFormer/dataset.py`, 원본 의존성 목록, RGB 체크포인트, 입력 데이터와 평가 자산을 별도로 확보해야 한다. [원본 식별 기록](../../../SegFormer/OVERVIEW.md)

정성 이미지, 개별 입력, 모델 가중치, 백업 압축본, 전체 실행 디렉터리는 공개 커밋 범위에서 제외한다.
