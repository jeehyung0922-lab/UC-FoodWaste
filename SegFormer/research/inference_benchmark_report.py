"""Seed-level Phase 9 plots and research report."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from multiseed_statistics import MODELS

COLORS=dict(zip(MODELS,("#395d82","#148060","#994322")))


def report(out,records,summary,tests,integrated):
    figures=out/"figures"
    figures.mkdir()
    indexed={(r["model"],r["batch"],r["metric"]):r for r in summary}

    def finish(fig,name):
        fig.savefig(figures/f"{name}.png",dpi=180)
        plt.close(fig)

    def seed_plot(ax,batch,key,label):
        for i,m in enumerate(MODELS):
            r=indexed[m,batch,key]
            ax.errorbar(i,r["mean"],yerr=r["sd"],fmt="o",color=COLORS[m],capsize=4)
            values=[r[key] for r in records if r["model"]==m and r["batch"]==batch]
            ax.scatter(i+np.linspace(-.12,.12,10),values,s=12,color=COLORS[m],alpha=.55)
        ax.set(xticks=range(3),xticklabels=MODELS,ylabel=label,title=f"Batch {batch} | mean ± sample SD")

    for batch,key,label,name in ((1,"mean_batch_ms","Batch latency (ms)","batch1_latency"),
                                 (2,"images_per_second","Throughput (images/s)","batch2_throughput")):
        fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
        seed_plot(ax,batch,key,label)
        finish(fig,name)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for batch,ax in zip((1,2),axes):
        seed_plot(ax,batch,"mean_batch_ms","Batch latency (ms)")
    finish(fig,"latency_mean_sd")

    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    ax.bar(MODELS,[next(r["parameters"] for r in records if r["model"]==m)/1e6 for m in MODELS],
           color=[COLORS[m] for m in MODELS])
    ax.set(ylabel="Total parameters (millions)")
    finish(fig,"parameters")
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for batch,ax in zip((1,2),axes):
        for j,(key,label) in enumerate((("peak_allocated_bytes","Allocated"),("peak_reserved_bytes","Reserved"))):
            vals=[indexed[m,batch,key] for m in MODELS]
            ax.bar(np.arange(3)+(j-.5)*.35,[r["mean"]/1024**3 for r in vals],.35,
                   yerr=[r["sd"]/1024**3 for r in vals],label=label)
        ax.set(xticks=range(3),xticklabels=MODELS,ylabel="Peak CUDA memory (GiB)",title=f"Batch {batch} | mean ± sample SD")
        ax.legend(frameon=False)
    finish(fig,"cuda_memory")

    def scatter(ax,batch,xkey,ykey,xscale,xlabel,ylabel):
        for model in MODELS:
            subset=[r for r in integrated if r["model"]==model and r["batch"]==batch and r[ykey] is not None]
            if not subset:
                continue
            x=[r[xkey]*xscale for r in subset]
            y=[100*r[ykey] for r in subset]
            ax.scatter(x,y,color=COLORS[model],alpha=.35,s=16)
            ax.scatter(np.mean(x),np.mean(y),color=COLORS[model],marker="D",s=50,label=model)
        ax.set(xlabel=xlabel,ylabel=f"Frozen Holdout {ylabel} (%)")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False,fontsize=8)

    panels=(("region_recall","Overall Region Recall"),("small_recall","Small Region Recall"),
            ("pixel_recall","Pixel Recall"),("iou","IoU"),("auspro","AUsPRO"))
    for batch in (1,2):
        fig,axes=plt.subplots(2,3,figsize=(14,8),layout="constrained")
        for ax,(key,label) in zip(axes.flat,panels):
            scatter(ax,batch,"mean_batch_ms",key,1,f"Batch {batch} latency (ms)",label)
        axes.flat[-1].axis("off")
        finish(fig,f"performance_vs_latency_batch{batch}")
    fig,ax=plt.subplots(figsize=(7,4),layout="constrained")
    scatter(ax,1,"parameters","iou",1e-6,"Total parameters (millions)","IoU")
    finish(fig,"performance_vs_parameters")

    lines=["# Phase 9 · Final inference benchmark","",
           "| Model | Batch | Mean ± sample SD (ms) | 95% t CI (ms) | Images/s |",
           "|---|---:|---:|---:|---:|"]
    for model in MODELS:
        for batch in (1,2):
            r=indexed[model,batch,"mean_batch_ms"]
            q=indexed[model,batch,"images_per_second"]
            lines.append(f"| {model} | {batch} | {r['mean']:.3f} ± {r['sd']:.3f} | {r['ci_low']:.3f}–{r['ci_high']:.3f} | {q['mean']:.2f} |")
    lines+=["","| Batch | Pair | Mean paired difference (ms) | Holm p | Cohen dz |","|---|---|---:|---:|---:|"]
    for r in tests:
        p="undefined" if r["p_holm"] is None else f"{r['p_holm']:.5g}"
        dz="undefined" if r["dz"] is None else f"{r['dz']:.3f}"
        lines.append(f"| {r['batch']} | {r['pair']} | {r['mean_difference_ms']:.3f} | {p} | {dz} |")
    lines+=["","FP32 full forward plus aligned logits. Times exclude disk I/O, transfer and softmax. "
             "The exploratory tests use ten paired checkpoint means per model and batch on one GPU. "
             "GPU state, clocks, temperature and sequence may contribute to variation. Checkpoints "
             "and CUDA repetitions are observational units on the same hardware. Individual t intervals "
             "are unadjusted. Holdout performance is from frozen Phase 8-B reports. Full operation "
             "count coverage was not established."]
    (out/"benchmark_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
