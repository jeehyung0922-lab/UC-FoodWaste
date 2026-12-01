"""Evaluate M01 sensor removal and compare with existing M02 Validation results."""
import argparse
import json
from pathlib import Path

import numpy as np
from evaluate_sssa_ablation import (ACTIVE, PAIRS, compare, csv_rows, csv_save, load_bundle,
                                   load_probability, match_maps, sha)


def curve(path):
    data = csv_rows(path/"threshold_curve.csv")[::-1]
    return [100*float(r["pixel_fpr"]) for r in data], [100*float(r["region_recall"]) for r in data]


def main(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if args.out.exists():
        raise FileExistsError(args.out)
    asset,data,pixels = load_bundle(args.assets)
    manifest = json.loads((args.reference_eval/"evaluation_manifest.json").read_text(encoding="utf-8"))
    if manifest["asset"] != asset or manifest["asset_manifest_sha256"] != sha(args.assets/"asset_manifest.json"):
        raise ValueError("M01 reference uses different evaluation assets")
    full = args.m01/"full/probabilities"
    found = match_maps(full,data["images"])
    if {n:dict(file=p.name,sha256=sha(p)) for n,p in found.items()} != manifest["probability_maps"]:
        raise ValueError("M01 Full maps differ from the original evaluator manifest")
    threshold = json.loads((args.reference_eval/"evaluation_summary.json").read_text(encoding="utf-8"))["selected_threshold"]
    if threshold != .087:
        raise ValueError("Unexpected original M01 Epoch 20 Threshold")
    analysis = args.out/"m01"
    compare(args.m01,args.assets,analysis,experiment="SF-MM-M01",expected_threshold=threshold)
    for mode in ACTIVE:
        m1=json.loads((analysis/"common_evaluator"/mode/"evaluation_manifest.json").read_text(encoding="utf-8"))
        m2=json.loads((args.m02_eval/"common_evaluator"/mode/"evaluation_manifest.json").read_text(encoding="utf-8"))
        keys=("asset","asset_manifest_sha256","protocol_sha256")
        if any(m1[k]!=m2[k] or m1[k]!=manifest[k] for k in keys):
            raise ValueError("Protocol or Validation asset mismatch between runs")
        if any(m["evaluator"]["source_sha256"]!=manifest["evaluator"]["source_sha256"] for m in (m1,m2)):
            raise ValueError("Evaluator source mismatch")
        maps2=match_maps(args.m02_maps/mode/"probabilities",data["images"])
        if {n:dict(file=p.name,sha256=sha(p)) for n,p in maps2.items()} != m2["probability_maps"]:
            raise ValueError(f"M02 {mode} map hashes differ from the stored evaluation")
        files=(args.m01/mode/"probabilities/input_metadata.json",args.m02_maps/mode/"probabilities/input_metadata.json")
        if any(sha(f)!=m["input_metadata_sha256"] for f,m in zip(files,(m1,m2),strict=True)):
            raise ValueError(f"{mode} input metadata differs from the respective evaluation")
        first,second=(json.loads(f.read_text(encoding="utf-8")) for f in files)
        if first["input_npz_sha256"]!=second["input_npz_sha256"] or first["sources"]!=second["sources"]:
            raise ValueError(f"{mode} Validation NPZ or bands differ between architectures")
    if any(float(r["threshold"])!=.185 for r in csv_rows(args.m02_eval/"fixed_threshold/summary.csv")):
        raise ValueError("Unexpected M02 fixed Threshold")

    def finish(fig,name):
        fig.savefig(args.out/(name+".png"),dpi=180)
        plt.close(fig)

    for kind, threshold_key in (("fixed_threshold","threshold"),("fpr_controlled","selected_threshold")):
        summaries, effects, paired, subgroups, grouped, stratified = [], [], [], [], [], []
        for model,root in (("M01",analysis),("M02",args.m02_eval)):
            folder=root/kind
            raw={r["mode"]:r for r in csv_rows(folder/"summary.csv")}
            subsets=csv_rows(folder/"size_material.csv")
            group_rows=csv_rows(folder/"groups.csv")
            subgroups.extend(dict(model=model,**r) for r in subsets)
            counts={(r["mode"],r["category"]):int(r["detected_regions"]) for r in subsets if r["dimension"]=="size"}
            metrics={}
            for mode in ACTIVE:
                record={k:float(raw[mode][k]) for k in (threshold_key,"region_recall","pixel_fpr","pixel_recall","pixel_precision","iou","spro")}
                if kind=="fpr_controlled":
                    record["auspro"]=float(raw[mode]["auspro"])
                record.update(detected=int(raw[mode]["detected_regions"]), small=counts[mode,"<5000"],tiny=counts[mode,"<1000"])
                metrics[mode]=record
            for mode,r in metrics.items():
                summaries.append(dict(model=model,mode=mode,**r,small_recall=r["small"]/42,tiny_recall=r["tiny"]/12,
                                      full_delta_detected=r["detected"]-metrics["full"]["detected"]))
            sizes={(r["mode"],r["dimension"],r["category"]):r for r in subsets}
            group_index={(r["mode"],r["group"]):r for r in group_rows}
            for a,b in PAIRS:
                delta={f"delta_{k}":metrics[b][k]-value for k,value in metrics[a].items()}
                delta.update({f"delta_{k}_pp":100*delta[f"delta_{k}"] for k in ("region_recall","pixel_fpr","pixel_recall","pixel_precision","iou","spro")})
                effects.append(dict(model=model,source=a,target=b,**delta,small_delta_pp=100*delta["delta_small"]/42,tiny_delta_pp=100*delta["delta_tiny"]/12))
                for (_, dimension, category), start in ((k, r) for k,r in sizes.items() if k[0]==a):
                    end=sizes[b,dimension,category]
                    stratified.append(dict(model=model,source=a,target=b,dimension=dimension,category=category,
                        delta_detected=int(end["detected_regions"])-int(start["detected_regions"]),
                        delta_recall_pp=100*(float(end["region_recall"])-float(start["region_recall"]))))
                for group in "ABCD":
                    start,end=(group_index[m,group] for m in (a,b))
                    grouped.append(dict(model=model,source=a,target=b,group=group,
                        delta_fpr_pp=100*(float(end["pixel_fpr"])-float(start["pixel_fpr"])),
                        delta_detected=int(end["detected_regions"])-int(start["detected_regions"])))
            paired.extend(dict(model=model,**r) for r in csv_rows(folder/"region_pairs.csv"))
        for name,table in (("summary",summaries),("pair_deltas",effects),("region_pairs",paired),("size_material",subgroups),
            ("size_material_deltas",stratified),("group_deltas",grouped),
            ("groups",[dict(model=m,**r) for m,d in (("M01",analysis),("M02",args.m02_eval)) for r in csv_rows(d/kind/"groups.csv")])):
            csv_save(args.out/f"{kind}_{name}.csv",table)
        panels=[("region_recall",100,"Region Recall (%)"),("small_recall",100,"<5,000 px Recall (%)"),
                ("tiny_recall",100,"<1,000 px Recall (%)"),("full_delta_detected",1,"Change vs Full (regions)"),
                ("pixel_fpr",100,"Pixel FPR (%)")]
        if kind=="fpr_controlled":
            panels.append(("auspro",100,"AUsPRO (%)"))
        fig,axes=plt.subplots(2,3,figsize=(14,7),layout="constrained")
        for ax,(key,scale,title) in zip(axes.flat,panels):
            for i,model in enumerate(("M01","M02")):
                ax.bar(np.arange(4)+(i-.5)*.36,[scale*r[key] for r in summaries if r["model"]==model],.36,label=model)
            ax.set(xticks=range(4),xticklabels=ACTIVE,ylabel=title)
            if key=="pixel_fpr":
                ax.axhline(2,ls="--",color=".4")
        if len(panels)<6:
            axes.flat[-1].axis("off")
        axes.flat[0].legend()
        fig.suptitle(kind.replace("_"," ") + " | fixed operating thresholds: M01 0.087, M02 0.185" if kind=="fixed_threshold" else "FPR-controlled | independently selected thresholds")
        finish(fig,kind)
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for ax,(m,root) in zip(axes,(("M01",analysis),("M02",args.m02_eval))):
        for mode in ACTIVE:
            ax.plot(*curve(root/"common_evaluator"/mode),label=mode)
        ax.axvline(2,ls="--",color=".4")
        ax.set(xlim=(0,5),xlabel="Pixel FPR (%)",ylabel="Region Recall (%)",title=m)
        ax.legend()
    finish(fig,"fpr_region_recall")
    if args.npz_dir:
        with np.load(pixels,allow_pickle=False) as archive:
            for model,maps_dir,evaluation in (("M01",args.m01,analysis),("M02",args.m02_maps,args.m02_eval)):
                root=evaluation/"fpr_controlled"
                candidates=csv_rows(root/"region_pairs.csv")
                for status in ("new_detection","new_miss"):
                    options=[r for r in candidates if r["source"]=="full" and r["status"]==status]
                    if not options:
                        continue
                    r=min(options,key=lambda x:int(x["area"]))
                    name=r["id"].split(":")[0]
                    with np.load(args.npz_dir/f"{name}.npz",allow_pickle=False) as packed:
                        rgb=np.clip(packed["image"][...,[2,1,0]],0,1)
                    rows_by_id={v["id"]:v for v in csv_rows(root/"full_regions.csv")}
                    mask=np.zeros(rgb.shape[:2],bool)
                    mask.flat[archive[rows_by_id[r["id"]]["key"]]]=True
                    yy,xx=np.where(mask)
                    crop=np.s_[max(0,yy.min()-30):yy.max()+31,max(0,xx.min()-30):xx.max()+31]
                    fig,axes=plt.subplots(1,3,figsize=(10,4),layout="constrained")
                    axes[0].imshow(rgb[crop])
                    axes[0].set_title("RGB")
                    for ax,mode in zip(axes[1:],("full",r["target"])):
                        pred=load_probability(maps_dir/mode/"probabilities"/f"{name}.npy").reshape(mask.shape)
                        t=next(float(x["selected_threshold"]) for x in csv_rows(root/"summary.csv") if x["mode"]==mode)
                        out=rgb.copy()
                        selected=pred>=np.float32(t)
                        out[selected]=.5*out[selected]+.5*np.array([.1,.85,.25])
                        ax.imshow(out[crop])
                        ax.contour(mask[crop],levels=[.5],colors=["cyan"])
                        ax.set_title(f"{mode} | threshold {t:.3f}")
                    for ax in axes:
                        ax.axis("off")
                    fig.suptitle(f"{model} | {r['id']} | {status} | prediction green, target Polygon cyan")
                    finish(fig,f"{model}_{status}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("m01","m02-maps","m02-eval","assets","reference-eval","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--npz-dir",type=Path)
    main(parser.parse_args())
