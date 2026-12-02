"""Prespecified seed-level statistics and figures for Phase 8-B."""
import csv
import itertools
import math
from pathlib import Path

import numpy as np
from scipy import stats
from hyperparameter_search import atomic, read, rows

SEEDS=tuple(range(43,53))
MODELS=("rgb","early_fusion","sssa")
PAIRS=(("early_fusion","rgb"),("sssa","rgb"),("early_fusion","sssa"))
PRIMARY="small_recall"
METRICS=(PRIMARY,"region_recall","tiny_recall","auspro","spro","iou","pixel_precision","pixel_recall",
         "pixel_fpr","detected_regions","missed_regions","tp","fp","fn","tn")
PLAN=dict(seed_list=list(SEEDS),primary=PRIMARY,confirmatory_split="test",validation_tests="exploratory, separately corrected",
          units="paired seeds on fixed split",n=10,df=9,alpha=.05,pairs=[list(p) for p in PAIRS],
          ci="unadjusted two-sided Student t 95%",effect="paired Cohen dz",correction="Holm per split, family size 3",
          sensitivity="two-sided exact enumeration of 1024 sign flips; symmetric paired differences under null",
          undefined="zero sample SD: t, p, dz and Shapiro undefined; sign flip retained",
          selection=["mean_small_recall","mean_region_recall","mean_auspro","fixed model order on exact tie"])


def table(path,data):
    if not data:
        raise ValueError(f"Empty report: {path}")
    with path.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def describe(values):
    x=np.asarray(values,dtype=float)
    if len(x)!=10 or not np.isfinite(x).all():
        raise ValueError("Expected ten finite paired seeds")
    mean=float(x.mean())
    sd=float(x.std(ddof=1)) if np.ptp(x) else 0.0
    se=sd/math.sqrt(10)
    margin=float(stats.t.ppf(.975,9))*se
    return dict(n=10,mean=mean,sd=sd,median=float(np.median(x)),minimum=float(x.min()),
                maximum=float(x.max()),se=se,ci_low=mean-margin,ci_high=mean+margin)


def holm(values):
    adjusted=[None]*len(values)
    ordered=sorted((p,i) for i,p in enumerate(values) if p is not None)
    running=0
    for rank,(p,i) in enumerate(ordered):
        running=max(running,min(1,(len(values)-rank)*p))
        adjusted[i]=running
    return adjusted


def paired(a,b):
    diff=np.asarray(a)-np.asarray(b)
    d=describe(diff)
    zero=float(d["sd"])==0
    t=None if zero else d["mean"]/d["se"]
    p=None if zero else float(2*stats.t.sf(abs(t),9))
    check=None if zero else stats.shapiro(diff)
    q1,q3=np.percentile(diff,[25,75])
    iqr=q3-q1
    exact=np.array(list(itertools.product((-1,1),repeat=10)))@diff/10
    perm=float(np.mean(np.abs(exact)>=abs(d["mean"])-1e-15))
    return dict(**d,df=9,t=t,p_raw=p,dz=None if zero else d["mean"]/d["sd"],permutation_p=perm,
                shapiro_w=None if zero else float(check.statistic),shapiro_p=None if zero else float(check.pvalue),
                outlier_seeds=",".join(str(s) for s,x in zip(SEEDS,diff) if x<q1-1.5*iqr or x>q3+1.5*iqr),
                degenerate=zero),diff.tolist()


def checked(data):
    lookup={(r["model"],r["seed"]):r for r in data}
    if len(data)!=30 or len(lookup)!=30 or set(lookup)!=set(itertools.product(MODELS,SEEDS)):
        raise ValueError("Exactly one result per model and seed 43–52 is required")
    return lookup


def analysis(splits):
    descriptives,tests,differences=[],[],[]
    for split,data in splits.items():
        all_=checked(data)
        for model in MODELS:
            for metric in METRICS:
                values=[all_[model,s].get(metric) for s in SEEDS]
                result=describe(values) if all(v is not None for v in values) else dict.fromkeys(
                    ("n","mean","sd","median","minimum","maximum","se","ci_low","ci_high"))
                descriptives.append(dict(split=split,model=model,metric=metric,**result))
        group=[]
        for left,right in PAIRS:
            pair=f"{left} - {right}"
            p,d=paired([all_[left,s][PRIMARY] for s in SEEDS],[all_[right,s][PRIMARY] for s in SEEDS])
            for seed,delta in zip(SEEDS,d):
                differences.append(dict(split=split,pair=pair,seed=seed,difference=delta,difference_pp=100*delta))
            group.append(dict(split=split,pair=pair,**p,mean_pp=100*p["mean"],
                              ci_low_pp=100*p["ci_low"],ci_high_pp=100*p["ci_high"]))
        for row,p,perm in zip(group,holm([r["p_raw"] for r in group]),holm([r["permutation_p"] for r in group])):
            row.update(p_holm=p,significant=None if p is None else p<.05,permutation_p_holm=perm,
                       absolute_dz=None if row["dz"] is None else abs(row["dz"]))
        tests.extend(group)
    return descriptives,tests,differences


def report(root,out,splits,frozen):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stats_rows,tests,diffs=analysis(splits)
    out.mkdir()
    figures=out/"figures"
    figures.mkdir()
    for split,data in splits.items():
        table(out/f"{split}_per_seed.csv",data)
        table(out/f"{split}_summary.csv",[r for r in stats_rows if r["split"]==split])
    table(out/"paired_differences.csv",diffs)
    table(out/"paired_t_tests.csv",tests)
    for filename,keys in (("effect_sizes",("mean_pp","dz","absolute_dz","degenerate")),
                          ("permutation_tests",("permutation_p","permutation_p_holm")),
                          ("statistical_assumptions",("shapiro_w","shapiro_p","outlier_seeds","degenerate"))):
        table(out/(filename+".csv"),[dict(split=r["split"],pair=r["pair"],**{k:r[k] for k in keys}) for r in tests])
    table(out/"thresholds.csv",[dict(model=r["model"],seed=r["seed"],threshold=r["threshold"]) for r in frozen["runs"]])
    cost=[]
    def finish(fig,name):
        png,pdf=(figures/f"{name}.{ext}" for ext in ("png","pdf"))
        fig.savefig(png,dpi=175)
        try:
            fig.savefig(pdf,dpi=175)
        except ImportError:
            # Application Control may block fontTools native extensions.
            from PIL import Image
            with Image.open(png) as image:
                image.convert("RGB").save(pdf,resolution=175)
        plt.close(fig)
    for model in MODELS:
        fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
        history=[rows(root/r["epochs_csv"]) for r in frozen["runs"] if r["model"]==model]
        for record,log in zip((r for r in frozen["runs"] if r["model"]==model),history,strict=True):
            cost.append(dict(model=model,seed=record["seed"],train_seconds=sum(float(r["train_seconds"]) for r in log),
                             peak_bytes=max(int(r["train_peak_allocated_bytes"]) for r in log)))
        for ax,col in zip(axes,("train_loss","val_loss")):
            values=np.array([[float(r[col]) for r in log] for log in history])
            x=np.arange(1,values.shape[1]+1)
            for y in values:
                ax.plot(x,y,color="#6094a8",alpha=.35)
            mean,sd=values.mean(0),values.std(0,ddof=1)
            ax.plot(x,mean,color="black")
            ax.fill_between(x,mean-sd,mean+sd,color="#6094a8",alpha=.2,label="Mean ± sample SD")
            ax.set(xlabel="Epoch",ylabel=col.replace("_"," "))
            ax.legend(frameon=False)
        fig.suptitle(f"{model} | 10 seeds | Gamma differs by model")
        finish(fig,model+"_learning")
    table(out/"training_cost.csv",cost)
    fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
    for ax,key,scale,title in zip(axes,("train_seconds","peak_bytes"),(1,1/1024**3),("Training time (s)","GPU peak allocated (GiB)")):
        ax.boxplot([[r[key]*scale for r in cost if r["model"]==m] for m in MODELS])
        ax.set(xticks=(1,2,3),xticklabels=MODELS,ylabel=title)
    finish(fig,"training_cost")
    for split,data in splits.items():
        by=checked(data)
        fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
        values=[[100*by[m,s][PRIMARY] for s in SEEDS] for m in MODELS]
        for i,m in enumerate(MODELS):
            r=next(r for r in stats_rows if r["split"]==split and r["model"]==m and r["metric"]==PRIMARY)
            axes[0].errorbar(i,100*r["mean"],yerr=100*(r["ci_high"]-r["mean"]),fmt="o")
        axes[0].set(title="Mean ± 95% t CI")
        axes[1].boxplot(values,positions=(0,1,2))
        for i,y in enumerate(values):
            axes[1].scatter(np.full(10,i),y,s=12)
        axes[1].set(title="Seed observations")
        for j in range(10):
            axes[2].plot(range(3),[v[j] for v in values],"o-",alpha=.4)
        axes[2].set(title="Paired by seed")
        for ax in axes:
            ax.set(xticks=range(3),xticklabels=MODELS,ylabel="Small Region Recall (%)")
        fig.suptitle(f"{split} | n=10 seeds")
        finish(fig,split+"_primary")
        fig,axes=plt.subplots(2,4,figsize=(13,7),layout="constrained")
        for ax,key in zip(axes.flat,("region_recall","tiny_recall","pixel_fpr","auspro","iou","pixel_recall","spro","pixel_precision")):
            v=[r for r in stats_rows if r["split"]==split and r["metric"]==key]
            ax.bar(MODELS,[100*r["mean"] if r["mean"] is not None else np.nan for r in v])
            ax.set(title=key.replace("_"," "),ylabel="Mean (%)")
        finish(fig,split+"_secondary")
        fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
        for ax,(left,right) in zip(axes,PAIRS):
            d=[r["difference_pp"] for r in diffs if r["split"]==split and r["pair"]==f"{left} - {right}"]
            stats.probplot(d,plot=ax)
            ax.set_title(f"{left} − {right}")
        finish(fig,split+"_qq")
        fig,axes=plt.subplots(1,4,figsize=(14,4),layout="constrained")
        current=[r for r in tests if r["split"]==split]
        for i,r in enumerate(current):
            x=[v["difference_pp"] for v in diffs if v["split"]==split and v["pair"]==r["pair"]]
            axes[0].scatter(x,np.full(10,i),s=12)
            axes[1].errorbar(r["mean_pp"],i,xerr=r["ci_high_pp"]-r["mean_pp"],fmt="o")
            if r["dz"] is not None:
                axes[2].scatter(r["dz"],i)
            for key,marker in (("p_raw","o"),("p_holm","x")):
                if r[key] is not None:
                    axes[3].scatter(r[key],i,marker=marker,label=key if i==0 else None)
        for ax,title in zip(axes,("Paired differences (%p)","Mean difference ± 95% CI (%p)","Cohen dz","Raw and Holm p")):
            ax.set(xlabel=title,yticks=range(3),yticklabels=[r["pair"] for r in current] if ax==axes[0] else [])
        axes[3].axvline(.05,ls="--",color=".5")
        if axes[3].get_legend_handles_labels()[0]:
            axes[3].legend()
        finish(fig,split+"_paired_statistics")
        fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
        for record in data:
            path=root/record["result_path"]
            curve=rows(path/"threshold_curve.csv") if split=="validation" else read(path)["curve"]
            ax.plot([100*float(r["pixel_fpr"]) for r in curve],[100*float(r["region_recall"]) for r in curve],
                    alpha=.25,color={"rgb":"#395d82","early_fusion":"#148060","sssa":"#994322"}[record["model"]],
                    label=record["model"] if record["seed"]==43 else None)
        ax.set(xlim=(0,5),xlabel="Global Pixel FPR (%)",ylabel="Region Recall (%)")
        ax.legend(frameon=False)
        finish(fig,split+"_fpr_region_recall")
        fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
        for i,model in enumerate(MODELS):
            rates=[]
            for key in ("tiny_recall","small_recall","region_recall"):
                sampled=[r[key] for r in data if r["model"]==model]
                rates.append(100*np.mean(sampled) if all(x is not None for x in sampled) else np.nan)
            ax.bar(np.arange(3)+(i-1)*.25,rates,.24,label=model)
        ax.set(xticks=range(3),xticklabels=("<1,000","<5,000","All"),ylabel="Mean Region Recall (%)")
        ax.legend()
        finish(fig,split+"_size_recall")
    if "test" in splits:
        fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
        for model in MODELS:
            vals=[next(r["mean"] for r in stats_rows if r["model"]==model and r["split"]==part and r["metric"]==PRIMARY)
                  for part in ("validation","test")]
            ax.plot(("Validation","Holdout"),100*np.array(vals),"o-",label=model)
        ax.set(ylabel="Mean Small Region Recall (%)")
        ax.legend()
        finish(fig,"validation_test")
    atomic(out/"statistical_results.json",dict(plan=PLAN,descriptives=stats_rows,paired_tests=tests,differences=diffs))
    notes=["# Phase 8-B · Multi-seed report","",f"Validation representative: {frozen['representative']}.",""]
    for split,data in splits.items():
        notes += [f"## {split.title()}","", "| Model | Small Recall mean (%) | 95% t CI (%) | Overall Recall (%) | Pixel FPR (%) |",
                  "|---|---:|---:|---:|---:|"]
        for model in MODELS:
            by={r["metric"]:r for r in stats_rows if r["split"]==split and r["model"]==model}
            r=by[PRIMARY]
            notes.append(f"| {model} | {100*r['mean']:.2f} | {100*r['ci_low']:.2f}–{100*r['ci_high']:.2f} | "
                         f"{100*by['region_recall']['mean']:.2f} | {100*by['pixel_fpr']['mean']:.3f} |")
        notes += ["","| Pair | Mean change (%p) | 95% CI (%p) | Holm p | Cohen dz |","|---|---:|---:|---:|---:|"]
        for r in (x for x in tests if x["split"]==split):
            p="undefined" if r["p_holm"] is None else f"{r['p_holm']:.5g}"
            dz="undefined" if r["dz"] is None else f"{r['dz']:.3f}"
            notes.append(f"| {r['pair']} | {r['mean_pp']:.2f} | {r['ci_low_pp']:.2f}–{r['ci_high_pp']:.2f} | {p} | {dz} |")
        notes += [""]
        by_mean={(r["model"],r["metric"]):r["mean"] for r in stats_rows if r["split"]==split}
        for model in MODELS:
            iou=by_mean[model,"iou"]
            area=by_mean[model,"auspro"]
            over=sum(r["pixel_fpr"]>.02 for r in data if r["model"]==model)
            formatted_iou="undefined" if iou is None else f"{100*iou:.2f}%"
            formatted_area="undefined" if area is None else f"{area:.6f}"
            notes.append(f"- {model}: mean IoU {formatted_iou}, mean AUsPRO {formatted_area}, "
                         f"{over}/10 operating points above the 2% FPR limit.")
        notes.append("")
    notes += ["## Interpretation limits","",
              "Ten paired seeds quantify training variation on fixed data and fixed initial weights. The sample "
              "size was chosen for practical reasons. Individual t intervals are unadjusted. Validation tests "
              "are exploratory. Shapiro–Wilk has limited power with ten differences. Exact sign flips assume "
              "symmetry or exchangeability under the null. A nonsignificant comparison provides insufficient evidence "
              "of a difference. The optimized models differ in architecture and permitted training settings. "
              "The controlled settings were not repeated across these seeds."]
    (out/"multiseed_report.md").write_text("\n".join(notes)+"\n",encoding="utf-8")
