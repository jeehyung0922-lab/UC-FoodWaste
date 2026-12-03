"""Phase 10 figures from frozen result records and independently calculated tables."""
from collections import Counter
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .statistics_analysis import (OUT,SEG,ROOT,MS,ST,BENCH,MODELS,NAMES,SEEDS,PAIRS,PRIMARY,SECONDARY,
                                 rows,read,save,sha)

FIG = OUT/"figures"
COLORS = dict(zip(MODELS,("#395d82","#148060","#994322")))
LABELS = dict(region_recall="Overall Region Recall",small_recall="Small Region Recall",
    tiny_recall="Tiny Region Recall",pixel_recall="Pixel Recall",pixel_precision="Pixel Precision",
    pixel_fpr="Pixel FPR",iou="IoU",auspro="AUsPRO",spro="sPRO")
SOURCES={}


def finish(fig,name,sources,conditions):
    FIG.mkdir(exist_ok=True)
    png,pdf=(FIG/f"{name}.{x}" for x in ("png","pdf"))
    fig.savefig(png,dpi=180)
    try:
        fig.savefig(pdf)
        vector=True
    except ImportError:
        pdf.unlink(missing_ok=True)
        vector=False
    SOURCES[name]=dict(inputs=[dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)) for p in dict.fromkeys(sources)],
                       conditions=conditions,vector_pdf=vector)
    plt.close(fig)


def layout(n=1,wide=8):
    return plt.subplots(1,n,figsize=(wide,4.5),layout="constrained")


def visualizations(data,summaries,tests,diffs,cost,cost_summary,train,freeze):
    fig,ax=layout()
    ax.axis("off")
    labels=("Team baseline","RGB reproduction","Baseline error analysis","Loss comparison","Early Fusion","S-SSA",
            "Sensor ablation","Hyperparameter tuning","Multi-seed Validation","Frozen Holdout + statistics",
            "Inference benchmark","Qualitative evidence")
    for i,label in enumerate(labels):
        row,col=divmod(i,3)
        x=.18+.32*(col if row%2==0 else 2-col)
        y=.88-.24*row
        ax.text(x,y,label,ha="center",va="center",transform=ax.transAxes,
                bbox={"boxstyle":"round,pad=.5","facecolor":"#edf4f6","edgecolor":"#395d82"})
        if i:
            ax.annotate("",xy=(x,y),xytext=prior,xycoords=ax.transAxes,textcoords=ax.transAxes,
                        arrowprops=dict(arrowstyle="->",color=".4",shrinkA=60 if row==prior_row else 20,
                                        shrinkB=60 if row==prior_row else 20))
        prior=(x,y)
        prior_row=row
    finish(fig,"research_flow",[ROOT/"EXPERIMENT_LOG.md",ST/"test_per_seed.csv"],"Chronological study sequence")

    loss=SEG/"rgb_loss_comparison/epoch20_comparison.csv"
    r=rows(loss)
    fig,ax=layout()
    ax.bar([v["experiment"] for v in r],[int(v["small_detected"]) for v in r],color="#395d82")
    ax.set(ylabel="Small regions detected / 42",ylim=(0,42),title="Loss comparison | Seed 42, Epoch 20, Validation")
    finish(fig,"loss_comparison",[loss],"Small detections at selected Validation operating points")
    sensor=SEG/"modality_comparison/fpr_controlled_summary.csv"
    r=rows(sensor)
    fig,ax=layout()
    for i,m in enumerate(("M01","M02")):
        subset=[v for v in r if v["model"]==m]
        ax.bar(np.arange(4)+(i-.5)*.34,[100*float(v["small_recall"]) for v in subset],.34,label=m)
    ax.set(xticks=range(4),xticklabels=[v["mode"] for v in subset],ylabel="Small Region Recall (%)",ylim=(0,100))
    ax.legend()
    finish(fig,"sensor_ablation",[sensor],"Validation, FPR ≤ 2%, independently selected thresholds")
    hpo=SEG/"hyperparameter_tuning_analysis/research_analysis/all_81_candidates.csv"
    r=rows(hpo)
    fig,axes=plt.subplots(3,3,figsize=(11,8),layout="constrained")
    for m,axs in zip(MODELS,axes):
        for e,ax in zip((10,20,30),axs):
            subset={(float(v["lr"]),int(float(v["gamma"]))):float(v["small_detected"]) for v in r
                    if v["model"]==m and float(v["epoch"])==e}
            img=np.array([[subset[l,g] for g in (1,2,3)] for l in (3e-5,6e-5,1e-4)])
            pic=ax.imshow(img,vmin=15,vmax=42,cmap="viridis")
            for y,x in np.ndindex(img.shape):
                ax.text(x,y,f"{img[y,x]:.0f}",ha="center",va="center",color="white" if img[y,x]<30 else "black")
            ax.set(title=f"{NAMES[m]} / E{e}",xticks=range(3),xticklabels=(1,2,3),yticks=range(3),yticklabels=("3e-5","6e-5","1e-4"),
                   xlabel="Focal gamma",ylabel="LR")
    fig.colorbar(pic,ax=axes,label="Small regions detected / 42")
    finish(fig,"hpo_heatmap",[hpo],"81 Seed 42 candidates; Validation FPR cap")

    fig,axes=layout(2,11)
    for ax,(split,lookup) in zip(axes,data.items()):
        for s in SEEDS:
            ax.plot(range(3),[100*lookup[m,s][PRIMARY] for m in MODELS],color=".6",alpha=.5,marker=".")
        for i,m in enumerate(MODELS):
            r=next(r for r in summaries[split] if r["model"]==m and r["metric"]==PRIMARY)
            ax.errorbar(i,100*r["mean"],yerr=100*(r["ci_high"]-r["mean"]),capsize=4,fmt="D",color=COLORS[m])
        ax.set(xticks=range(3),xticklabels=[NAMES[m] for m in MODELS],ylabel="Small Region Recall (%)",title=split.title())
    ds=[ST/"validation_per_seed.csv",ST/"test_per_seed.csv"]
    finish(fig,"seed_distribution",ds,"Lines pair seeds; diamonds mean with 95% t CI")

    fig,axes=layout(2,11)
    for ax,key in zip(axes,(PRIMARY,"pixel_fpr")):
        for m in MODELS:
            vals=[[100*data[split][m,s][key] for s in SEEDS] for split in data]
            for y,z in zip(*vals):
                ax.plot((0,1),(y,z),alpha=.16,color=COLORS[m])
            ax.plot((0,1),[np.mean(v) for v in vals],"o-",label=NAMES[m],color=COLORS[m])
        if key=="pixel_fpr":
            ax.axhline(2,color=".3",ls="--")
        ax.set(xticks=(0,1),xticklabels=("Validation","Holdout"),ylabel=LABELS[key]+" (%)")
        ax.legend()
    finish(fig,"validation_holdout",ds,"Same seed and frozen operating threshold; separate split denominators")
    fig,ax=layout()
    for i,m in enumerate(MODELS):
        vals=[100*data["test"][m,s]["pixel_fpr"] for s in SEEDS]
        ax.scatter(i+np.linspace(-.14,.14,10),vals,c=COLORS[m],label=f"{NAMES[m]}: {sum(v>2 for v in vals)}/10 above cap")
    ax.axhline(2,color="black",ls="--")
    ax.set(xticks=range(3),xticklabels=[NAMES[m] for m in MODELS],ylabel="Holdout Pixel FPR (%)")
    ax.legend()
    finish(fig,"fpr_limit_exceedance",[ds[1]],"Fixed Holdout thresholds, point per seed")

    fig,axes=layout(2,12)
    primary=[r for r in tests if r["split"]=="test" and r["metric"]==PRIMARY]
    for i,r in enumerate(primary):
        paired=[100*v["difference"] for v in diffs if v["split"]=="test" and v["metric"]==PRIMARY
                and (v["left"],v["right"])==(r["left"],r["right"])]
        axes[0].scatter(paired,np.full(10,i),alpha=.65)
        axes[1].errorbar(100*r["mean"],i,xerr=100*(r["ci_high"]-r["mean"]),fmt="o",capsize=4)
    for ax,label in zip(axes,("Paired difference (pp)","Mean difference and 95% t CI (pp)")):
        ax.axvline(0,color=".4",ls="--")
        ax.set(yticks=range(3),yticklabels=[NAMES[r["left"]]+" − "+NAMES[r["right"]] for r in primary],xlabel=label)
    finish(fig,"paired_differences_and_forest",[OUT/"tables/all_metric_pairwise.csv",OUT/"tables/paired_differences.csv"],
           "Holdout primary; identical seed pairs; individual unadjusted intervals")
    fig,axes=layout(2,14)
    for ax,split in zip(axes,data):
        keys=(PRIMARY,*SECONDARY)
        by={(r["metric"],r["left"],r["right"]):r for r in tests if r["split"]==split}
        p=np.array([[by[k,a,b]["p_holm_metric" if k==PRIMARY else "p_holm_secondary24"] for a,b in PAIRS] for k in keys],float)
        ax.imshow(np.where(np.isnan(p),np.nan,p<.05),vmin=0,vmax=1,cmap="Greens")
        for i,j in np.ndindex(p.shape):
            ax.text(j,i,"N/A" if not np.isfinite(p[i,j]) else f"{p[i,j]:.3g}",ha="center",va="center",
                    color="white" if np.isfinite(p[i,j]) and p[i,j]<.05 else "black",fontsize=8)
        ax.set(yticks=range(9),yticklabels=[LABELS[k] for k in keys],xticks=range(3),
               xticklabels=("EF − RGB","S-SSA − RGB","EF − S-SSA"),title=split.title())
    finish(fig,"all_metric_significance",[OUT/"tables/all_metric_pairwise.csv"],
           "Holm 3 primary and Holm 24 secondary, separately per split; green <0.05")

    strata=[]
    sources=[]
    edges=(0,1000,5000,10000,25000,float("inf"))
    for split,lookup in data.items():
        for (m,s),r in lookup.items():
            path=MS/r["result_path"]
            path=path/"per_region_metrics.csv" if split=="validation" else path
            sources.append(path)
            rr=rows(path) if split=="validation" else read(path)["regions"]
            for lo,hi in zip(edges,edges[1:]):
                sub=[v for v in rr if lo<=int(v["area"])<hi]
                n=sum(v["detected"] in ("True",True) for v in sub)
                strata.append(dict(split=split,model=m,seed=s,lo=lo,hi=hi,regions=len(sub),detected=n,recall=n/len(sub) if sub else None))
    save("size_binned_recall",strata)
    fig,axes=layout(2,12)
    for split,ax in zip(data,axes):
        for i,m in enumerate(MODELS):
            subset=[r for r in strata if r["split"]==split and r["model"]==m]
            values=[np.mean([r["recall"]*100 for r in subset if r["lo"]==lo and r["recall"] is not None]) for lo in edges[:-1]]
            ax.bar(np.arange(5)+(i-1)*.24,values,.23,color=COLORS[m],label=NAMES[m])
        ax.set(xticks=range(5),xticklabels=("<1k","1–<5k","5–<10k","10–<25k","≥25k"),ylim=(0,105),ylabel="Mean Region Recall (%)",title=split.title())
        ax.legend()
    finish(fig,"size_region_recall",[OUT/"tables/size_binned_recall.csv",*sources],"Disjoint Polygon pixel-area bins, equally weighted seed mean")

    fig,axes=plt.subplots(2,3,figsize=(13,7),layout="constrained")
    logs=[]
    for i,m in enumerate(MODELS):
        recs=[r for r in freeze["runs"] if r["model"]==m]
        for j,key in enumerate(("train_loss","val_loss")):
            ax=axes[j,i]
            hist=[]
            for r in recs:
                p=MS/r["epochs_csv"]
                logs.append(p)
                v=[float(x[key]) for x in rows(p)]
                hist.append(v)
                color="#b64037" if m=="sssa" and r["seed"]==44 else COLORS[m]
                ax.plot(range(1,len(v)+1),v,alpha=1 if color=="#b64037" else .26,color=color,
                        label="Seed 44" if color=="#b64037" else None)
            mean=np.mean(hist,axis=0)
            ax.plot(range(1,len(mean)+1),mean,color="black",label="Mean")
            ax.set(title=NAMES[m],xlabel="Epoch",ylabel=key.replace("_"," "))
            ax.legend()
    finish(fig,"learning_curves",logs,"Seed trajectories; Focal Gamma differs by model; S-SSA seed 44 highlighted")

    fig,axes=layout(2,11)
    for ax,k in zip(axes,("mean_batch_ms","images_per_second")):
        for i,b in enumerate((1,2)):
            vals=[next(r for r in cost_summary if r["model"]==m and r["batch"]==b and r["metric"]==k) for m in MODELS]
            ax.bar(np.arange(3)+(i-.5)*.34,[r["mean"] for r in vals],.34,yerr=[r["sd"] for r in vals],label=f"Batch {b}")
        ax.set(xticks=range(3),xticklabels=[NAMES[m] for m in MODELS],ylabel="Batch latency (ms)" if k=="mean_batch_ms" else "Throughput (images/s)")
        ax.legend()
    finish(fig,"inference_latency_fps",[BENCH/"latency_samples.csv"],"Mean ± seed sample SD, independently aggregated")
    for key,xlabel,name in (("mean_batch_ms","Batch 1 latency (ms)","performance_latency"),
                            ("parameters","Total parameters (millions)","performance_parameters"),
                            ("train_seconds","Training time (h)","performance_training_cost")):
        fig,axes=layout(2,10)
        for ax,metric in zip(axes,(PRIMARY,"iou")):
            for m in MODELS:
                subset=[r for r in cost if r["batch"]==1 and r["model"]==m]
                xs=[train[m,r["seed"]][key]/3600 if key=="train_seconds" else r[key]/(1e6 if key=="parameters" else 1) for r in subset]
                ys=[100*data["test"][m,r["seed"]][metric] for r in subset]
                ax.scatter(xs,ys,s=14,alpha=.40,color=COLORS[m])
                ax.scatter(np.mean(xs),np.mean(ys),marker="D",label=NAMES[m],color=COLORS[m])
            ax.set(xlabel=xlabel,ylabel=f"Holdout {LABELS[metric]} (%)")
            ax.legend()
        finish(fig,name,[OUT/"tables/final_performance_cost.csv"],"Matching seed, marker diamond = model mean")


def qualitative(freeze):
    from matplotlib.colors import ListedColormap

    asset_dir=MS/"holdout_assets"
    am=asset_dir/"asset_manifest.json"
    bundle=read(asset_dir/"regions.json")
    asset=read(am)
    originals=ROOT/"data/multimodal/test_images"
    assert read(originals/"manifest.json")["split_sha256_lf"]==asset["split_sha256"]
    assert sha(asset_dir/"pixels.npz")==asset["pixels.npz"] and sha(asset_dir/"regions.json")==asset["regions.json"]
    specs,results,maps_root,manifest_files={}, {}, {}, {}
    for m in MODELS:
        frozen=next(r for r in freeze["runs"] if r["model"]==m and r["seed"]==43)
        path=MS/frozen["folder"]/"holdout_result.json"
        r=read(path)
        assert r["threshold"]==frozen["threshold"] and r["assets_sha256"]==sha(am)
        matches=[p for p in path.parent.glob("test_export_*/probabilities/export_manifest.json")
                 if sha(p)==r["export_manifest_sha256"]]
        assert len(matches)==1
        manifest_files[m]=matches[0]
        maps_root[m]=matches[0].parent
        specs[m]=read(matches[0])
        results[m]=r
        assert specs[m]["npz"]==r["test_npz_sha256"]
    reference=specs["rgb"]["npz"]
    ids={i["filename"] for i in bundle["images"]}
    assert set(reference)==ids and all(specs[m]["npz"]==reference and set(specs[m]["maps"])==ids for m in MODELS)
    per_region={m:{r["id"]:r for r in results[m]["regions"]} for m in MODELS}
    labels={r["id"]:r for r in bundle["regions"]}
    assert all(set(per_region[m])==set(labels) for m in MODELS)

    choices=[]
    missing=[]
    ordering=lambda r:(r["area"]>=1000,r["area"],r["id"])
    patterns={"common_success":(1,1,1),"common_miss":(0,0,0),"fusion_only":(0,1,0),
              "rgb_only":(1,0,0),"sssa_only":(0,0,1)}
    for label,target in patterns.items():
        options=[r for rid,r in labels.items() if tuple(per_region[m][rid]["detected"] for m in MODELS)==target]
        if options:
            choices.append((label,min(options,key=ordering)))
        else:
            missing.append(label)
    for label in sorted({r["label"] for r in labels.values()}-{r["label"] for _,r in choices}):
        choices.append(("material_"+label,min((r for r in labels.values() if r["label"]==label),key=ordering)))

    audit=[]
    with np.load(asset_dir/"pixels.npz",allow_pickle=False) as bits:
        sums={m:np.zeros(4,dtype=np.int64) for m in MODELS}
        background,foreground={},{}
        def binary(m,name):
            path=maps_root[m]/(name+".npy")
            assert sha(path)==specs[m]["maps"][name]
            p=np.load(path,allow_pickle=False)
            assert p.shape==(512,768) and p.dtype==np.float32 and np.isfinite(p).all()
            return p>=np.float32(results[m]["threshold"])
        for name in sorted(ids):
            gt=np.zeros((512,768),bool)
            gt.flat[bits["g_"+name]]=True
            fp=[]
            for m in MODELS:
                pred=binary(m,name)
                counts=[np.count_nonzero(mask) for mask in (pred&gt,pred&~gt,~pred&gt,~pred&~gt)]
                sums[m]+=counts
                fp.append(counts[1])
            if not gt.any():
                background[name]=max(fp)-min(fp)
            else:
                foreground[name]=max(fp)-min(fp)
        for m in MODELS:
            assert list(sums[m])==[results[m]["metrics"][k] for k in ("tp","fp","fn","tn")]
        if background:
            name=min(background,key=lambda n:(-background[n],n))
            choices.append(("background_fp",dict(filename=name,id="",label="",area=0)))
        else:
            missing.append("background_fp")
        if not any(background.values()) and any(foreground.values()):
            name=min(foreground,key=lambda n:(-foreground[n],n))
            choices.append(("foreground_fp_difference",dict(filename=name,id="",label="",area=0)))
        cmap=ListedColormap(["#151d24","#36b377","#ed8645","#8b80e5"])
        for tag,r in choices:
            name=r["filename"]
            rgb_path=originals/(name+".npz")
            assert sha(rgb_path)==reference[name],f"Sensor input digest differs for {name}"
            with np.load(rgb_path,allow_pickle=False) as packed:
                assert packed.files==["image"] and packed["image"].shape==(512,768,19)
                rgb=np.clip(packed["image"][...,[2,1,0]].astype(np.float32),0,1)
            gt=np.zeros((512,768),bool)
            gt.flat[bits["g_"+name]]=True
            polygon=np.zeros_like(gt)
            if r["id"]:
                polygon.flat[bits[r["key"]]]=True
                yy,xx=np.where(polygon)
                crop=np.s_[max(0,yy.min()-45):yy.max()+46,max(0,xx.min()-45):xx.max()+46]
            else:
                crop=np.s_[:,:]
            fig,axes=plt.subplots(2,4,figsize=(14,7),layout="constrained")
            axes[0,0].imshow(rgb[crop])
            axes[0,0].set_title("Registered RGB")
            axes[1,0].imshow(gt[crop],cmap="gray",vmin=0,vmax=1)
            axes[1,0].set_title("Binary GT")
            record=dict(case=tag,image=name,region=r["id"],material=r["label"],area=r["area"],seed=43)
            files=[am,asset_dir/"regions.json",asset_dir/"pixels.npz",rgb_path]
            for j,m in enumerate(MODELS,1):
                pred=binary(m,name)
                detect=""
                if r["id"]:
                    hits=int(np.count_nonzero(pred&polygon))
                    target=per_region[m][r["id"]]
                    assert hits==target["overlap_px"] and (10*hits>=r["area"])==target["detected"]
                    detect=" · hit" if target["detected"] else " · miss"
                record[m+"_detected"]=detect.strip(" ·") or "N/A"
                record[m+"_fp_px"]=int(np.count_nonzero(pred&~gt))
                record[m+"_fn_px"]=int(np.count_nonzero(~pred&gt))
                record[m+"_threshold"]=results[m]["threshold"]
                axes[0,j].imshow(pred[crop],cmap="gray",vmin=0,vmax=1)
                axes[0,j].set_title(f"{NAMES[m]} · t={results[m]['threshold']:.3f}{detect}")
                errors=(pred&gt).astype(np.uint8)+2*(pred&~gt)+3*(~pred&gt)
                axes[1,j].imshow(errors[crop],cmap=cmap,vmin=0,vmax=3)
                files.extend((manifest_files[m],maps_root[m]/(name+".npy"),MS/f"{m}/seed_043/holdout_result.json"))
            for ax in axes.flat:
                if polygon.any():
                    ax.contour(polygon[crop],levels=[.5],colors=["cyan"],linewidths=.65)
                ax.axis("off")
            fig.suptitle(f"Seed 43 | {tag.replace('_',' ')} | {r['id'] or name} | {r['label']} {r['area']} px")
            fig.supxlabel("Cyan: target polygon · Green: TP · Orange: FP · Purple: FN · Panels share the same crop")
            finish(fig,"qual_"+tag,files,"Fixed Seed 43; original per-run thresholds; registered H512×W768 grid")
            audit.append(record)
    save("qualitative_cases",audit)
    return missing
