"""Run Phase 10 integration without writing to any source experiment directory."""
import json
import math

from .statistics_analysis import (OUT,SEG,ROOT,MS,ST,BENCH,MODELS,NAMES,SEEDS,PAIRS,PRIMARY,SECONDARY,
                                 clinical,compute_cost,rows,read,save,sha)
from .figures_analysis import LABELS,SOURCES,qualitative,visualizations


def text(name,body):
    (OUT/f"{name}.md").write_text(body+"\n",encoding="utf-8")


def mdtable(headers,data):
    def line(values):
        return "| "+" | ".join(map(str,values))+" |"
    return "\n".join([line(headers),line(["---"]*len(headers)),*(line(r) for r in data)])


def stage_tables(summary):
    team=ROOT/"runs/common_evaluation/team_results/comparison_v01/model_comparison.csv"
    recovery=SEG/"SF-RGB-R01/evaluation/evaluation_summary.json"
    loss=SEG/"rgb_loss_comparison/epoch20_comparison.csv"
    modal=SEG/"multimodal_comparison/epoch20_comparison.csv"
    sssa=SEG/"sssa_comparison/epoch20_comparison.csv"
    hpo=SEG/"hyperparameter_tuning_analysis/research_analysis/all_81_candidates.csv"
    sensor=SEG/"modality_comparison"
    reports=[]
    def normalized(stage,model,r,path):
        return dict(stage=stage,model=model,split="validation",seed=42 if stage not in ("team","reproduction") else "",
                    **{k:r.get(k,"") for k in ("region_recall","small_recall","tiny_recall","iou","pixel_fpr",
                                               "pixel_recall","pixel_precision","spro","auspro","selected_threshold")},
                    source=path.relative_to(ROOT).as_posix())
    for r in rows(team):
        reports.append(normalized("team",r["model"],r,team))
    recovered=read(recovery)
    size=rows(recovery.with_name("per_region_metrics.csv"))
    for limit,label in ((1000,"tiny_recall"),(5000,"small_recall")):
        a=[r for r in size if int(r["area"])<limit]
        recovered[label]=sum(r["detected"]=="True" for r in a)/len(a)
    reports.append(normalized("reproduction","SF-RGB-R01",recovered,recovery))
    for stage,path in (("loss_controlled",loss),("input_modalities_controlled",modal),("architecture_controlled",sssa)):
        for r in rows(path):
            model=r.get("experiment") or r["model"]
            if "minus" not in model:
                reports.append(normalized(stage,model,r,path))
    for policy in ("fixed_threshold","fpr_controlled"):
        path=sensor/f"{policy}_summary.csv"
        values=rows(path)
        save("sensor_ablation_"+policy,values)
        for r in values:
            row={**r,"selected_threshold":r.get("selected_threshold",r.get("threshold"))}
            reports.append(normalized("ablation_"+policy,f'{r["model"]} / {r["mode"]}',row,path))
    save("hpo_all_candidates",rows(hpo))
    winners=SEG/"hyperparameter_tuning_analysis/summary/winners.csv"
    for r in rows(winners):
        reports.append(normalized("optimized_seed42",r["model"],r,winners))
    save("historical_performance",reports)
    final=[dict(r,aggregation="single_checkpoint") for r in reports]
    for split,data in summary.items():
        for model in MODELS:
            values={r["metric"]:r["mean"] for r in data if r["model"]==model}
            record=normalized("multiseed",model,values,ST/f"{split}_per_seed.csv")
            final.append(dict(record,split=split,seed="43–52",aggregation="mean_of_10_seeds"))
    save("overall_performance_comparison",final)
    specs=[]
    entries=[(f"SF-RGB-T{i:02d}","loss_controlled","rgb") for i in range(1,5)]
    entries += [("SF-MM-M01","input_modalities_controlled","early_fusion"),("SF-MM-M02","architecture_controlled","sssa")]
    for run,stage,model in entries:
        path=SEG/run/"run_config.json"
        cfg=read(path)
        c=cfg["controls"]
        specs.append(dict(stage=stage,id=run,model=model,seed=c["seed"],lr=c["learning_rate"],gamma=cfg["gamma"],
            epochs=cfg["epochs"],loss=cfg["loss"],batch=c["batch_size"],modalities="+".join(c["modalities"]),
            source=path.relative_to(ROOT).as_posix()))
    for r in rows(winners):
        specs.append(dict(stage="optimized_seed42",id=r["trial"],model=r["model"],seed=42,lr=r["lr"],gamma=r["gamma"],
            epochs=r["epoch"],loss="focal-dice",batch=2,modalities="rgb" if r["model"]=="rgb" else "rgb+msi+thermal",
            source=winners.relative_to(ROOT).as_posix()))
    for r in read(MS/"frozen_manifest.json")["runs"]:
        specs.append(dict(stage="multiseed",id=r["folder"],model=r["model"],seed=r["seed"],lr=r["lr"],gamma=r["gamma"],
            epochs=r["epochs"],loss="focal-dice",batch=2,modalities="rgb" if r["model"]=="rgb" else "rgb+msi+thermal",
            source=(MS/"frozen_manifest.json").relative_to(ROOT).as_posix()))
    specs.extend([
        dict(stage="team",id="YOLO-ADE20K and team SegFormer",source=team.relative_to(ROOT).as_posix(),
             evaluation="Common Validation, each model's own threshold"),
        dict(stage="reproduction",id="SF-RGB-R01",model="rgb",modalities="rgb",source=recovery.relative_to(ROOT).as_posix(),
             evaluation="Frozen teammate checkpoint, FP32 Validation"),
        dict(stage="sensor_ablation",id="M01/M02 Epoch 20",modalities="full/no_msi/no_thermal/rgb_only",
             source=(sensor/"fpr_controlled_summary.csv").relative_to(ROOT).as_posix(),
             evaluation="Seed 42, separate fixed threshold and FPR-controlled tables"),
        dict(stage="inference_benchmark",id="Phase 9",seed="43–52",batch="1 or 2",
             source=(BENCH/"benchmark_config.json").relative_to(ROOT).as_posix(),
             evaluation="Synthetic RTX 5090 IEEE FP32; 50 warmups, 200 samples per cell"),
    ])
    save("experimental_conditions",specs)


def inferential_report(data,summary,tests,diffs,thresholds,cost_summary,latency_tests,missing):
    def p(v):
        return "—" if v is None else f"{v:.5g}"
    pairnames=lambda r:f'{NAMES[r["left"]]} − {NAMES[r["right"]]}'
    lines=["# 독립 통계 재계산","",
           "Holdout Small Region Recall만 사전 지정 확인 분석이다. Validation 및 보조 지표는 탐색 분석이다. "
           "각 Split에서 동일 Seed 43–52의 10개 쌍으로 계산했다. 95% t CI는 개별 비교 구간이다.",""]
    significant=[]
    for split,stats_rows in summary.items():
        title="Holdout" if split=="test" else "Validation"
        lines+=["## "+title,"",
                "이 표의 `***`는 해당 모델과 RGB의 차이에 대해 **지정된 Holm 보정 p < 0.05**를 뜻한다. "
                "Primary는 세 비교 Holm, 보조 지표는 Split별 전체 24개 Holm이다. 통상적인 별표 관례와 다르며 감소 방향도 표시한다.",""]
        summary_table=[]
        ix={(r["model"],r["metric"]):r for r in stats_rows}
        lookup={(r["metric"],r["left"],r["right"]):r for r in tests if r["split"]==split}
        for metric in (PRIMARY,*SECONDARY):
            scale=1 if metric=="auspro" else 100
            digits=4 if scale==1 else 2
            cols=[]
            for m in MODELS:
                r=ix[m,metric]
                sig=lookup.get((metric,m,"rgb"))
                adj=sig["p_holm_metric" if metric==PRIMARY else "p_holm_secondary24"] if sig else None
                cols.append(f'{scale*r["mean"]:.{digits}f} ± {scale*r["sd"]:.{digits}f}'+(r"\*\*\*" if adj is not None and adj<.05 else ""))
            summary_table.append([LABELS[metric]+(" (0–1)" if scale==1 else " (%)"),*cols,
                *[f'{scale*ix[m,metric]["delta_vs_rgb"]:+.{digits}f}' for m in MODELS[1:]]])
        lines+=[mdtable(("지표","RGB","Early Fusion","S-SSA","EF − RGB","S-SSA − RGB"),summary_table),"",
                "모델 차이의 단위는 비율 지표에서 %p, AUsPRO에서 원 척도다.",""]
        compare=[]
        for r in (v for v in tests if v["split"]==split):
            key=r["metric"]
            adj=r["p_holm_metric"] if key==PRIMARY else r["p_holm_secondary24"]
            scale=1 if key=="auspro" else 100
            mark=r"\*\*\*" if adj is not None and adj<.05 else ""
            if mark:
                significant.append((split,key,r["left"],r["right"],adj))
            compare.append([LABELS[key],pairnames(r),f'{scale*r["mean"]:+.4f}'+mark,
                            f'[{scale*r["ci_low"]:+.4f}, {scale*r["ci_high"]:+.4f}]',p(r["p_raw"]),
                            p(r["p_holm_metric"]),p(r["p_holm_secondary24"]),p(r["dz"])])
        lines+=[mdtable(("지표","대응 비교","평균 차이","95% CI","Raw p","지표별 Holm","보조 24개 Holm","Cohen dz"),compare),""]
        start=max(i for i,line in enumerate(lines) if line=="## "+title)
        text(f"final_{split}_table","\n".join(lines[start:]))
    lines+=["## 해석","",
            "Shapiro–Wilk와 exact sign-flip은 진단 및 보조 검정으로 함께 기록했다. 소표본 정규성 진단만으로 "
            "주 검정을 바꾸지 않았다. 비유의 결과만으로 효과 부재나 동등성을 주장할 수 없다. 탐지·미탐 수와 confusion "
            "matrix는 기술통계이며 각 비율과 중복되는 독립 발견으로 세지 않는다.",""]
    text("statistical_analysis_report","\n".join(lines))
    return significant


def seed44(data,thresholds,freeze):
    record=next(r for r in freeze["runs"] if r["model"]=="sssa" and r["seed"]==44)
    log=rows(MS/record["epochs_csv"])
    history=[]
    for r in freeze["runs"]:
        if r["model"]!="sssa":
            continue
        history.extend(dict(seed=r["seed"],**v) for v in rows(MS/r["epochs_csv"]))
    save("sssa_seed44_learning_context",history)
    out=[]
    for split,lookup in data.items():
        for k in (PRIMARY,*SECONDARY,"detected_regions","small_detected","tiny_detected"):
            v=lookup["sssa",44][k]
            others=[lookup["sssa",s][k] for s in SEEDS if s!=44]
            out.append(dict(split=split,metric=k,seed44=v,other9_mean=sum(others)/9,other9_min=min(others),other9_max=max(others),
                            difference=v-sum(others)/9))
    save("sssa_seed44_context",out)
    binned=[r for r in rows(OUT/"tables/size_binned_recall.csv") if r["model"]=="sssa"]
    buckets=[]
    for r in (x for x in binned if x["seed"]=="44"):
        others=[float(x["recall"]) for x in binned if x["seed"]!="44" and x["split"]==r["split"] and x["lo"]==r["lo"] and x["recall"]]
        upper=r["hi"] if r["hi"]!="inf" else "∞"
        buckets.append([r["split"],r["lo"]+"–<"+upper,r["detected"]+"/"+r["regions"],
                        f"{100*sum(others)/len(others):.2f}%" if others else "—"])
    sizes=mdtable(("Split","크기 구간 (px)","Seed 44 탐지 / 영역","다른 9개 평균 Recall"),buckets)
    terminal=log[-1]
    min_val=min(log,key=lambda r:float(r["val_loss"]))
    return f"""S-SSA Seed 44의 동결 Threshold는 **{thresholds["sssa",44]:.3f}**이다. 마지막 Epoch Train/Validation Loss는
{float(terminal["train_loss"]):.4f}/{float(terminal["val_loss"]):.4f}이며, 가장 낮은 Validation Loss는 Epoch {min_val["epoch"]}의
{float(min_val["val_loss"]):.4f}였다. 확정된 최종 Epoch와 Threshold를 유지했다.

{mdtable(("Split·지표","Seed 44","다른 9개 평균","다른 9개 범위"),[
    [r["split"]+" "+LABELS[r["metric"]],f'{r["seed44"]*100:.2f}%',f'{r["other9_mean"]*100:.2f}%',
     f'{r["other9_min"]*100:.2f}–{r["other9_max"]*100:.2f}%'] for r in out
    if r["metric"] in (PRIMARY,"region_recall","tiny_recall","pixel_recall","pixel_precision","pixel_fpr")])}

{sizes}

Seed 44는 전체 주 분석에 포함했다. 위 표는 다른 9개 Seed와의 기술적 대조다. 학습 곡선과 운영 지표만으로 급락의 원인을 특정할 수 없다."""


def main():
    OUT.mkdir(parents=True)
    data,summary,tests,diffs,thresholds,freeze=clinical()
    cost,cost_summary,latency_tests,train=compute_cost(data)
    stage_tables(summary)
    visualize_args=(data,summary,tests,diffs,cost,cost_summary,train,freeze)
    visualizations(*visualize_args)
    missing=qualitative(freeze)
    sig=inferential_report(data,summary,tests,diffs,thresholds,cost_summary,latency_tests,missing)
    seed_note=seed44(data,thresholds,freeze)
    text("sssa_seed44_analysis","# S-SSA Seed 44\n\n"+seed_note)
    from PIL import Image
    inventory=read(MS.parent.parent/"inventory.json")
    backed=MS.parent
    assert len(inventory)==5977 and {p.relative_to(backed).as_posix() for p in backed.rglob("*") if p.is_file()}=={
        r["path"] for r in inventory}
    for r in inventory:
        p=backed/r["path"]
        assert p.stat().st_size==int(r["bytes"]) and sha(p)==r["sha256"].lower(),p
    for name in SOURCES:
        with Image.open(OUT/"figures"/(name+".png")) as image:
            image.verify()
    assert len(rows(OUT/"tables/all_metric_pairwise.csv"))==54
    assert len(rows(OUT/"tables/final_performance_cost.csv"))==60
    assert len(rows(OUT/"tables/hpo_all_candidates.csv"))==81
    text("verification_report",f"""# Phase 10 검증

- 실행 종료 후 백업 인벤토리의 5,977개 상대 경로·파일 크기·SHA-256을 모두 대조했다.
- 원본 CSV에서 Validation 및 Holdout 모델·Seed 조합 각각 30개, 분모 242/42/12 및 260/52/21, confusion 기반 지표를 검증했다.
- 각 Split의 30개 Threshold를 Freeze 및 기존 Run 결과와 대조했다. 60개 결과 JSON의 SHA-256은 기존 보고서 입력 해시와 일치했다.
- 주 지표 대응 검정 6개를 재계산해 기존 t·CI·raw/Holm p·dz·Shapiro·sign-flip과 대조했다. 보조 검정은 각 Split별 24개다.
- CUDA 원시 타이밍 12,000개를 측정 JSON과 대조했다. Batch별 대응 검정 6개, 평균·SD·CI·P95·throughput 등을 재계산하고 저장된 Phase 9 결과로 검산했다.
- Seed 43 패널은 84개 이미지에서 각 모델 confusion 및 지도 해시를 대조하고 선택 Polygon의 overlap과 탐지 여부를 재확인했다.
- PNG {len(SOURCES)}개를 재개방해 검증했다. 벡터 PDF {sum(f["vector_pdf"] for f in SOURCES.values())}개. 통합 표에서 HPO 81개·비용 결합 60개·대응 검정 54개 행을 확인했다.
- 미확보 사례 범주는 {', '.join(missing) if missing else '없다'}.
- 원본 실험 및 데이터 파일은 읽기 전용으로 사용했다. 운영 Threshold 재선정, GPU 추론 및 학습은 수행하지 않았다.""")
    (OUT/"figure_provenance.json").write_text(json.dumps(SOURCES,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    report(data,summary,tests,train,sig,missing)


def report(data,summary,tests,train,sig,missing):
    ix={(split,r["model"],r["metric"]):r for split,values in summary.items() for r in values}
    test_table=[]
    for m in MODELS:
        reps=data["test"]
        test_table.append([NAMES[m],*[f'{100*ix["test",m,k]["mean"]:.2f} ± {100*ix["test",m,k]["sd"]:.2f}%' for k in (PRIMARY,"region_recall","iou","pixel_fpr")],
                            f'{sum(reps[m,s]["pixel_fpr"]>.02 for s in SEEDS)}/10'])
    primary=[r for r in tests if r["split"]=="test" and r["metric"]==PRIMARY]
    bullets="\n".join(f"- {split} · {LABELS[metric]} · {NAMES[a]} − {NAMES[b]} · Holm p={p:.5g}" for split,metric,a,b,p in sig)
    text("final_research_report",f"""# UC-FoodWaste 최종 연구 통합

Early Fusion은 동결 Holdout의 평균 소형 및 전체 Region Recall이 가장 높았다. 주 지표의 세 사전 지정 대응 검정은 Holm 0.05에서 모두 비유의였다. 추론 측정에서 Early Fusion의 Batch 1 평균은 RGB와 가까웠고, S-SSA는 두 Batch 모두 더 오래 걸렸다.

{mdtable(("모델","소형 Recall","전체 Recall","IoU","Pixel FPR","FPR >2%"),test_table)}

{mdtable(("Holdout 주 비교","차이 (%p)","95% CI (%p)","Holm p","Cohen dz"),[
    (NAMES[r["left"]]+" − "+NAMES[r["right"]],f'{100*r["mean"]:+.2f}',f'[{100*r["ci_low"]:+.2f}, {100*r["ci_high"]:+.2f}]',
     f'{r["p_holm_metric"]:.5f}',f'{r["dz"]:+.3f}') for r in primary])}

## 연구의 흐름

1. **Team Baseline Comparison.** Validation 공통 평가에서 YOLO ADE20K 224/242, 팀원 SegFormer RGB 229/242를 탐지했다. 입력 전처리 차이가 있어 구조의 효과 분리는 어렵다. 검증 가능한 DeepLabV3+ 공통 결과를 찾지 못했다. SegFormer RGB 재현을 다음 단계로 정했다.
2. **RGB SegFormer Reproduction.** 원래 RGB 체크포인트의 0.137 운영점과 동일 Region ID 229개를 재현했다. 픽셀 단위 결과에는 차이가 있었다. 재현된 Validation을 대상으로 오류를 조사했다.
3. **Baseline Error Analysis.** 미탐 13개 중 12개가 5,000px 미만이었다. Group B의 image000300은 주석 누락 의심으로 기록됐다. 검수 기록을 GT 수정에 사용하지 않았다. 소형 탐지를 Loss 비교의 우선 지표로 삼았다.
4. **Loss Function Study.** 같은 Seed·20 Epoch의 CE+Dice, Focal+Dice, CE+Tversky, Size-aware CE+Dice에서 소형 탐지는 30·32·31·29/42였다. Focal+Dice를 멀티센서 비교에 사용했다. 단일 Seed 비교다.
5. **Early Fusion.** 같은 Loss·예산에서 RGB T02→19채널 M01은 전체 231→233, 소형 32→33이었다. MSI와 Thermal이 함께 추가됐다. 같은 19채널에서 별도 입력부를 시험할 기준으로 삼았다.
6. **S-SSA Architecture.** 같은 입력·Loss·20 Epoch에서 M01→M02는 전체 233→230, 소형 33→32, 초소형 6→7이었다. 입력 Stem 변경에는 초기화 차이도 포함된다. 다음으로 학습된 센서 의존도를 비교했다.
7. **Sensor Ablation Study.** 공통 FPR 제약에서 RGB-only M01/M02는 211/65개를 탐지했다. M01의 정규화 채널 제거와 M02의 특징 제거는 각각 다른 개입이다. 별도 모델 학습이나 센서 단독 효과로 해석할 수 없다.
8. **Hyperparameter Tuning.** Seed 42에서 각 모델 27개 Validation 후보를 평가해 RGB·Early Fusion H08/E20, S-SSA H07/E30을 선택했다. 같은 Validation을 선택·보고에 사용했으며 H05의 체크포인트 및 확률맵 완전 재현은 확인되지 않았다. 고정 설정을 새 Seed로 반복했다.
9. **Multi-seed Validation.** Seed 43–52, 30회 Run의 작은 Region Recall 평균은 68.33%, 76.90%, 66.43%였다. Early Fusion을 Validation 대표로 동결했다. 대표·Threshold 선정에 사용한 성능이다.
10. **Holdout Test.** 각자의 Validation Threshold를 고정했다. 전체·소형·초소형 분모는 260·52·21이고 모델별 9/10 Seed에서 FPR 2%를 초과했다. 운영점 차이가 그대로 반영된 결과다.
11. **Statistical Analysis.** CSV에서 독립 검산한 사전 지정 검정과 사후 탐색 보조 검정을 분리했다. 아래 목록은 적용한 Holm 보정 범위에서 p<0.05인 결과다. S-SSA Seed 44는 전체 결과에 포함했다.
12. **Inference Benchmark.** RTX 5090 IEEE FP32 Batch 1 평균은 RGB 4.284, Early Fusion 4.282, S-SSA 9.038ms였다. 200회 타이밍을 체크포인트별로 요약한 뒤 Seed를 대응시켰다. 단일 장비 결과이며 카메라 파이프라인 비용은 포함하지 않는다.
13. **Qualitative Analysis.** 고정 Seed 43, 동일 RGB·GT·Polygon과 동결 운영점으로 공통 성공·실패, 모델별 단독 검출, 재질 및 배경 오탐 사례를 구성했다. 미확보 범주: {', '.join(missing) if missing else '없음'}. 패널은 설명용이며 표본 전체의 정량 근거는 집계표에 있다.
14. **Final Contributions and Limitations.** 공통 평가, 센서와 입력부의 단계적 비교, 동결 Holdout, 비용–성능 연결을 하나의 재현 가능한 분석으로 정리했다. 각 단계의 통제 범위와 다중 비교 보정은 별도 문서에 명시했다.

## 보정 후 유의한 지표

{bullets or '해당 없음.'}

[분석 방법](experimental_methodology.md) · [전체 통계표](statistical_analysis_report.md) · [Seed 44 분석](sssa_seed44_analysis.md) · [자료 색인](results_index.md)
""")
    text("contributions_and_limitations","""# 연구 기여와 한계

## 기여

- 같은 고정 Split과 Polygon·픽셀 평가 계약으로 RGB 재현, Loss 비교, 멀티모달 Early Fusion과 S-SSA를 단계별로 평가했다.
- 센서 제거 시 고정 운영점과 FPR 제약 결과를 각각 기록했고, 모델별 Grid Search와 새 Seed 10개 반복으로 후보 선택과 최종 Holdout 평가를 구분했다.
- Seal과 Run별 Threshold 출처를 검증하고, 고정 Holdout 결과를 실제 CUDA 샘플에서 재계산한 비용에 대응시켰다.

## 한계

- Holdout의 Primary 유의성이 없으므로 모델 간 동등성이나 효과 부재를 판단할 수 없다. 탐색 보조 지표는 사후 검정이다.
- 동일 Holdout 사례를 공유하는 10개 Seed는 학습 변동성을 나타낸다. 독립 데이터셋 반복이나 초기화 다양성, 통계적 검정력 보장을 제공하지 않는다.
- 최적화된 구성의 성능에는 아키텍처·센서·학습 설정이 함께 포함된다. Controlled 설정의 반복 Seed 효과는 측정하지 않았다.
- 고정 Holdout Threshold에서 여러 Seed가 FPR 기준을 초과했다. 실제 운용 자료에서 별도 검증이 필요하다.
- RTX 5090 단일 장비의 Forward+정렬 측정은 전체 시스템 지연과 다르다. GFLOPs/MACs는 집계 범위가 검증되지 않아 N/A로 보존했다.
- 정성 그림은 사전 규칙으로 선정한 사례이며 데이터의 모든 변이를 설명하지 않는다. 원본 이미지 공개 권한을 확인하기 전에는 로컬에서만 보존한다.""")
    items=[p for p in sorted((OUT/"tables").glob("*.csv"))]+[p for p in sorted((OUT/"figures").glob("*.png"))]
    text("results_index","# 산출물 색인\n\n[그림 입력과 조건](figure_provenance.json) · [검증 보고서](verification_report.md)\n\n"+
         "\n".join(f"- [{p.name}]({p.relative_to(OUT).as_posix()})" for p in items))
    print("Phase 10 complete. Strict significant:",sig)


if __name__=="__main__":
    main()
