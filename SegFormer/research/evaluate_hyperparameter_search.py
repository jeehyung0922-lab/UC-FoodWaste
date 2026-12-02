"""Evaluate complete server exports and rank Phase 8 candidates per architecture."""
import argparse
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from hyperparameter_search import (ROOT, MODELS, EPOCHS, atomic, candidate_path, grid, read, rows, sha,
                                   verify_export, verify_training)
from summarize_loss_runs import evaluate_rows, save_csv

sys.path.insert(0,str(ROOT/"common_evaluator"))
from assets import load_bundle
from engine import evaluate, versions


def ranking(row):
    return (-row["small_detected"],-row["detected"],-row["auspro"],row["epoch"],
            abs(math.log(float(row["lr"])/6e-5)),abs(row["gamma"]-2),row["trial"])


def evaluate_search(args):
    plan=read(args.root/"search_config.json")
    manifest=read(args.root/"search_manifest.json")
    asset,bundle,_=load_bundle(args.assets)
    if (manifest["config_sha256"]!=sha(args.root/"search_config.json") or plan["trials"]!=list(grid())
            or plan["epochs"]!=list(EPOCHS) or len(manifest["trials"])!=27
            or manifest["candidates"]!=81 or manifest["maps"]!=6804 or plan["seed"]!=42
            or plan["split_sha256_lf"]!=asset["split_sha256"]
            or sorted(r["filename"] for r in bundle["images"])!=plan["ids"] or len(bundle["regions"])!=242):
        raise ValueError("Search Manifest or fixed Validation assets differ")
    expected={r["id"] for r in bundle["regions"]}
    protocol=sha(ROOT/"common_evaluator/protocol.json")
    evaluator=versions()["source_sha256"]
    results,strata,groups,history=[],[],[],{}
    args.out.mkdir(parents=True,exist_ok=True)
    for trial,item in zip(grid(),manifest["trials"],strict=True):
        # The server release wrote flat trial fields; earlier local exports nested them.
        recorded = item["trial"] if isinstance(item["trial"],dict) else {k:item[k] for k in trial}
        if recorded!=trial:
            raise ValueError("Manifest trial order differs")
        status=read(args.root/trial["folder"]/"status.json")
        if (status["state"]!="completed" or status["attempt"]!=item["attempt"]
                or status["exports"]!=item["exports"]):
            raise ValueError(f"Completed trial status differs from search manifest: {trial['folder']}")
        base=args.references/MODELS[trial["model"]]
        if sha(base/"run_config.json")!=plan["reference_config_sha256"][base.name]:
            raise ValueError("Controlled run configuration differs from server reference")
        attempt=args.root/trial["folder"]/f"attempt_{item['attempt']:03d}"
        cfg,log=verify_training(attempt,trial,read(base/"run_config.json"))
        if cfg["data_sha256"]!=plan["fingerprints"]:
            raise ValueError("Trial data fingerprints differ from the search")
        key=trial["model"],trial["trial"]
        history[key]=log
        for epoch in EPOCHS:
            record=item["exports"][str(epoch)]
            maps=candidate_path(attempt,epoch,record["version"])
            ck=attempt/f"checkpoints/epoch_{epoch:03d}"
            checked=verify_export(maps,ck,plan["ids"],plan["val_hash"])
            if checked!=record["manifest"]:
                raise ValueError(f"Candidate export changed: {maps}")
            path=args.out/"evaluations"/trial["folder"]/f"epoch_{epoch:03d}"
            if not path.exists():
                path.parent.mkdir(parents=True,exist_ok=True)
                with TemporaryDirectory(dir=path.parent) as tmp:
                    staging=Path(tmp)/"evaluation"
                    evaluate(f"{trial['model']} {trial['trial']} Epoch {epoch}",maps,args.assets,staging)
                    staging.rename(path.resolve())
            stored=read(path/"evaluation_manifest.json")
            if (stored["asset"]!=asset or stored["asset_manifest_sha256"]!=sha(args.assets/"asset_manifest.json")
                    or stored["protocol_sha256"]!=protocol or stored["evaluator"]["source_sha256"]!=evaluator
                    or stored["probability_maps"]!=checked["probability_maps"]
                    or stored["input_metadata_sha256"]!=checked["input_metadata_sha256"]):
                raise ValueError(f"Evaluation cannot be reused: {path}")
            metrics,breakdown,_=evaluate_rows(path,checked["weights_sha256"])
            if {r["id"] for r in rows(path/"per_region_metrics.csv")}!=expected:
                raise ValueError("Evaluated Region IDs differ")
            sizes={r["category"]:r for r in breakdown if r["dimension"]=="size"}
            if sizes["<5000"]["regions"]!=42 or sizes["<1000"]["regions"]!=12:
                raise ValueError("Unexpected small/tiny Region counts")
            summary=read(path/"evaluation_summary.json")
            label=dict(model=key[0],trial=key[1],lr=trial["lr"],gamma=trial["gamma"],epoch=epoch)
            results.append(dict(**label,**metrics,detected=summary["detected_regions"],
                                small_detected=sizes["<5000"]["detected"],tiny_detected=sizes["<1000"]["detected"],
                                parameters=cfg["parameters"],
                                train_seconds=sum(float(r["train_seconds"]) for r in log[:epoch]),
                                peak_allocated_bytes=max(int(r["train_peak_allocated_bytes"]) for r in log[:epoch])))
            strata.extend(dict(**label,**r) for r in breakdown)
            groups.extend(dict(**label,**r) for r in rows(path/"group_metrics.csv"))
    ranked={}
    for model in MODELS:
        candidates=[r for r in results if r["model"]==model and r["pixel_fpr"]<=.02]
        if len(candidates)!=27:
            raise ValueError(f"Expected 27 eligible candidates for {model}")
        ranked[model]=[dict(rank=i,**r) for i,r in enumerate(sorted(candidates,key=ranking),1)]
    return ranked,strata,groups,history


def report(args,ranked,strata,groups,history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output=args.out/"summary"
    output.mkdir(exist_ok=False)
    winners=[values[0] for values in ranked.values()]
    for model,values in ranked.items():
        save_csv(output/f"{model}_ranking.csv",values)
    save_csv(output/"winners.csv",winners)
    save_csv(output/"size_material.csv",strata)
    save_csv(output/"groups.csv",groups)
    reference={"rgb":args.references/"rgb_loss_comparison/evaluations/T02/epoch_020",
               "early_fusion":args.references/"multimodal_comparison/evaluations/epoch_020",
               "sssa":args.references/"sssa_comparison/evaluations/epoch_020"}
    prior=[]
    for model,folder in reference.items():
        manifest=read(folder/"evaluation_manifest.json")
        if (manifest["protocol_sha256"]!=sha(ROOT/"common_evaluator/protocol.json")
                or manifest["asset_manifest_sha256"]!=sha(args.assets/"asset_manifest.json")):
            raise ValueError(f"Controlled result uses different assets/protocol: {model}")
        hash=rows(args.references/MODELS[model]/"epochs.csv")[-1]["checkpoint_sha256"]
        m,parts,_=evaluate_rows(folder,hash)
        by_size={r["category"]:r for r in parts if r["dimension"]=="size"}
        prior.append(dict(model=model,stage="controlled",region_recall=m["region_recall"],
            small_recall=m["small_recall"],tiny_recall=m["tiny_recall"],auspro=m["auspro"],
            detected=read(folder/"evaluation_summary.json")["detected_regions"],
            small_detected=by_size["<5000"]["detected"],tiny_detected=by_size["<1000"]["detected"]))
        h05=next(r for r in ranked[model] if r["trial"]=="H05" and r["epoch"]==20)
        winner=ranked[model][0]
        for stage,r in (("H05_epoch20",h05),("optimized",winner)):
            prior.append(dict(model=model,stage=stage,**{k:r[k] for k in prior[-1] if k not in ("model","stage")}))
    save_csv(output/"controlled_vs_h05_vs_optimized.csv",prior)
    atomic(output/"selection.json",dict(provisional=True,seed=42,winners=winners,
           limitation="Same Validation used for candidate selection and reported metrics; no repeated seeds or Test.",
           controlled_vs_optimized=prior))

    def finish(fig,name):
        fig.savefig(output/f"{name}.png",dpi=170)
        plt.close(fig)
    for model,values in ranked.items():
        fig,axes=plt.subplots(1,3,figsize=(10,3.5),layout="constrained",sharey=True)
        for ax,epoch in zip(axes,EPOCHS):
            table={(r["lr"],r["gamma"]):r["small_detected"] for r in values if r["epoch"]==epoch}
            lr=("3e-5","6e-5","1e-4")
            image=ax.imshow([[table[l,g] for g in (1,2,3)] for l in lr],vmin=0,vmax=42,cmap="viridis")
            for y,l in enumerate(lr):
                for x,g in enumerate((1,2,3)):
                    ax.text(x,y,table[l,g],ha="center",va="center",color="white" if table[l,g]<27 else "black")
            ax.set(xticks=range(3),xticklabels=(1,2,3),yticks=range(3),yticklabels=lr,
                   xlabel="Focal Gamma",title=f"Epoch {epoch}")
        axes[0].set_ylabel("Learning rate")
        fig.colorbar(image,ax=axes,label="Small detections (of 42)")
        fig.suptitle(model+" | fixed Validation, FPR ≤ 2%")
        finish(fig,f"{model}_heatmap")
        fig,axes=plt.subplots(1,2,figsize=(9,4),layout="constrained")
        for ax,col in zip(axes,("train_loss","val_loss")):
            for (m,trial),log in history.items():
                if m==model:
                    ax.plot(range(1,31),[float(r[col]) for r in log],label=trial)
            ax.set(xlabel="Epoch",ylabel=col.replace("_"," "))
        axes[-1].legend(ncol=2,fontsize=8)
        fig.suptitle(model+" | loss scales can vary with Gamma")
        finish(fig,f"{model}_learning_curve")
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    for winner in winners:
        trial=next(t for t in grid() if (t["model"],t["trial"])==(winner["model"],winner["trial"]))
        curve=rows(args.out/"evaluations"/trial["folder"]/f"epoch_{winner['epoch']:03d}"/"threshold_curve.csv")
        ax.plot([100*float(r["pixel_fpr"]) for r in curve],[100*float(r["region_recall"]) for r in curve],label=winner["model"])
    ax.axvline(2,color=".4",ls="--")
    ax.set(xlim=(0,5),xlabel="Pixel FPR (%)",ylabel="Region Recall (%)",title="Selected candidates")
    ax.legend()
    finish(fig,"winner_fpr_region_recall")
    fig,axes=plt.subplots(1,4,figsize=(13,4),layout="constrained")
    for ax,key in zip(axes,("region_recall","small_recall","tiny_recall","auspro")):
        for index,stage in enumerate(("controlled","H05_epoch20","optimized")):
            data=[r for r in prior if r["stage"]==stage]
            ax.bar([i+(index-1)*.26 for i in range(3)],[100*r[key] for r in data],.25,label=stage)
        ax.set(xticks=range(3),xticklabels=MODELS,ylim=(0,105),title=key.replace("_"," "),ylabel="%")
    axes[0].legend(fontsize=8)
    finish(fig,"controlled_vs_optimized")
    fig,axes=plt.subplots(1,2,figsize=(8,4),layout="constrained")
    for ax,key,title in zip(axes,("train_seconds","peak_allocated_bytes"),("Training seconds to selected Epoch","CUDA peak allocated (GiB)")):
        ax.bar(list(MODELS),[r[key] if key=="train_seconds" else r[key]/1024**3 for r in winners])
        ax.set_title(title)
    finish(fig,"selected_training_cost")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("root","references","assets","out"):
        parser.add_argument("--"+k,required=True,type=Path)
    args=parser.parse_args()
    report(args,*evaluate_search(args))
