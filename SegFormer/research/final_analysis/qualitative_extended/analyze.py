"""Post-hoc ranks and panels from frozen Holdout exports."""
from collections import defaultdict
from fractions import Fraction
import csv
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ..statistics_analysis import MS, OUT as REPRODUCTION, ROOT

OUT = REPRODUCTION / "qualitative_extended"
MODELS=("rgb","early_fusion","sssa")
LABELS=("RGB model","Early Fusion","S-SSA")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def save(name,data):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def rank(row):
    return (-row["tier_pct"], row["area_px"]>=5000, -row["gap"], row["area_px"]>=1000,
            -row["fractions"][1],row["area_px"],row["region_id"],row["seed"])


def render(rgb,gt,polygon,predictions,row,bounds,path,scale):
    fig,axes=plt.subplots(2,5,figsize=(19,8.3),layout="constrained")
    axes[0,0].imshow(rgb[bounds])
    axes[0,0].set_title("Original RGB")
    axes[0,1].imshow(gt[bounds],cmap="gray",vmin=0,vmax=1)
    axes[0,1].set_title("Binary ground truth")
    axes[1,0].imshow(rgb[bounds])
    axes[1,0].set_title("RGB + target boundary")
    gt_overlay=rgb.copy()
    gt_overlay[gt]=.60*rgb[gt]+.40*np.array([.45,.66,1])
    axes[1,1].imshow(gt_overlay[bounds])
    axes[1,1].set_title("GT overlay")
    for i,(m,label,pred) in enumerate(zip(MODELS,LABELS,predictions,strict=True),2):
        ax=axes[0,i]
        ax.imshow(pred[bounds],cmap="gray",vmin=0,vmax=1)
        ax.set_title(f"{label}\nOverlap {row[m+'_overlap_pct']:.2f}% | t={row[m+'_threshold']:.3f}")
        overlay=rgb.copy()
        for mask,color in ((pred&gt,[.12,.84,.39]),(pred&~gt,[1,.37,.08]),(~pred&gt,[.68,.55,.98])):
            overlay[mask]=.48*rgb[mask]+.52*np.array(color)
        axes[1,i].imshow(overlay[bounds])
        axes[1,i].set_title(label+" overlay")
    boundary=polygon[bounds]
    for ax in axes.flat:
        if ax is not axes[0,0]:
            ax.contour(boundary,levels=[.5],colors=["cyan"],linewidths=.8)
        ax.axis("off")
    fig.suptitle(f"{row['region_id']} | Seed {row['seed']} | {row['material'].replace('_',' ')} | "
                 f"{row['area_px']:,} px | {scale} | frozen Holdout")
    fig.supxlabel("Cyan: target Polygon   Blue: binary GT overlay   Green: TP   Orange: FP   Purple: FN")
    fig.savefig(path,dpi=175)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True)
    frozen_path=MS/"frozen_manifest.json"
    freeze=sha(frozen_path)
    assert freeze==read(MS/"freeze_seal.json")["sha256"]
    frozen={(v["model"],v["seed"]):v for v in read(frozen_path)["runs"]}
    assets=MS/"holdout_assets"
    am=assets/"asset_manifest.json"
    meta=read(am)
    for key in ("pixels.npz","regions.json"):
        assert sha(assets/key)==meta[key]
    bundle=read(assets/"regions.json")
    regions={r["id"]:r for r in bundle["regions"]}
    assert len(regions)==260
    cache={}
    candidates=[]
    for seed in range(43,53):
        results={}
        for m in MODELS:
            record=frozen[m,seed]
            folder=MS/record["folder"]
            path=folder/"holdout_result.json"
            data=read(path)
            assert sha(path)==read(folder/"status.json")["test_result_sha256"]
            assert data["threshold"]==record["threshold"] and data["freeze_sha256"]==freeze and data["assets_sha256"]==sha(am)
            results[m]={r["id"]:r for r in data["regions"]}
            assert results[m].keys()==regions.keys()
            cache[m,seed]=(folder,data)
        for rid,r in regions.items():
            area=r["area"]
            hits=[]
            for m in MODELS:
                v=results[m][rid]
                assert all(v[k]==r[k] for k in ("area","label","filename","key"))
                hits.append(v["overlap_px"])
                assert v["detected"]==(10*hits[-1]>=area)
            if hits[1]*10<area or hits[0]*10>=area or hits[2]*10>=area:
                continue
            frac=tuple(Fraction(n,area) for n in hits)
            tier=next((t for t in (90,70,50) if frac[1]*100>=t),10)
            gap=frac[1]-max(frac[0],frac[2])
            row=dict(seed=seed,region_id=rid,image=r["filename"],material=r["label"],area_px=area,
                     size="tiny" if area<1000 else "small" if area<5000 else "large",
                     tier_pct=tier,gap_pp=float(100*gap),fractions=frac,gap=gap)
            for m,v,h in zip(MODELS,frac,hits):
                row.update({m+"_overlap_pct":float(100*v),m+"_overlap_px":h,m+"_threshold":frozen[m,seed]["threshold"]})
            candidates.append(row)
    ordered=sorted(candidates,key=rank)
    repeated=defaultdict(list)
    for r in ordered:
        repeated[r["region_id"]].append(r)
    def visible(r):
        return {k:v for k,v in r.items() if k not in ("gap","fractions")}
    save("all_candidates.csv",[dict(rank=i,**visible(r),exclusive_seeds=len(repeated[r["region_id"]]))
                               for i,r in enumerate(ordered,1)])
    save("seed43_candidates.csv",[visible(r) for r in ordered if r["seed"]==43])
    save("other_seed_candidates.csv",[visible(r) for r in ordered if r["seed"]!=43])
    save("repeated_regions.csv",[dict(region_id=k,image=v[0]["image"],material=v[0]["material"],area_px=v[0]["area_px"],
        exclusive_count=len(v),seeds=",".join(map(str,sorted(r["seed"] for r in v))),
        seeds_ge50=",".join(map(str,sorted(r["seed"] for r in v if r["tier_pct"]>=50))),
        best_early_fusion_pct=max(r["early_fusion_overlap_pct"] for r in v))
        for k,v in sorted(repeated.items(),key=lambda item:(-len(item[1]),item[0])) if len(v)>1])
    save("candidate_counts.csv",[dict(scope=scope,size=size,minimum_ef_overlap_pct=t,
        candidates=sum((scope=="all_seeds" or r["seed"]==43) and (size=="all" or r["size"]==size)
                       and r["tier_pct"]>=t for r in ordered))
        for scope in ("seed43","all_seeds") for size in ("all","tiny","small","large") for t in (90,70,50,10)])

    top=[]
    audited=[]
    # Report the ten highest ranked candidate pairs. Multiple seeds remain explicit.
    with np.load(assets/"pixels.npz",allow_pickle=False) as pixels:
        for index,row in enumerate(ordered,1):
            name,seed=row["image"],row["seed"]
            rgb_path=ROOT/"data/multimodal/test_images"/f"{name}.npz"
            gt,poly=(np.zeros((512,768),dtype=bool) for _ in range(2))
            gt.flat[pixels["g_"+name]]=True
            poly.flat[pixels[regions[row["region_id"]]["key"]]]=True
            assert poly.sum()==row["area_px"]
            predictions=[]
            provenance={"rgb_npz_sha256":sha(rgb_path)}
            for m in MODELS:
                folder,data=cache[m,seed]
                paths=[p for p in folder.glob("test_export_*/probabilities/export_manifest.json")
                       if sha(p)==data["export_manifest_sha256"]]
                assert len(paths)==1
                spec=read(paths[0])
                assert spec["npz"][name]==provenance["rgb_npz_sha256"]
                p=paths[0].parent/f"{name}.npy"
                assert sha(p)==spec["maps"][name]
                probabilities=np.load(p,allow_pickle=False)
                assert probabilities.shape==poly.shape and probabilities.dtype==np.float32 and np.isfinite(probabilities).all()
                pred=probabilities>=np.float32(row[m+"_threshold"])
                assert int((pred&poly).sum())==row[m+"_overlap_px"]
                provenance[m+"_map_sha256"]=spec["maps"][name]
                predictions.append(pred)
            with np.load(rgb_path,allow_pickle=False) as f:
                assert f.files==["image"] and f["image"].shape==(512,768,19)
                rgb=np.clip(f["image"][...,[2,1,0]].astype(np.float32),0,1)
            ys,xs=np.where(poly)
            # Keep 45px context and use the same geometry for all panes.
            crop=np.s_[max(0,ys.min()-45):ys.max()+46,max(0,xs.min()-45):xs.max()+46]
            local={}
            for m,pred in zip(MODELS,predictions,strict=True):
                positive=pred[crop]
                fp=int(np.count_nonzero(positive&~gt[crop]))
                local[m+"_crop_fp_pixels"]=fp
                local[m+"_crop_fp_fraction_of_prediction"]=fp/int(positive.sum()) if positive.any() else None
            audited.append(dict(rank=index,**visible(row),**local))
            if index>10:
                continue
            base=f"{index:02d}_seed{seed}_{row['region_id'].replace(':','_')}"
            render(rgb,gt,poly,predictions,row,np.s_[:,:],OUT/(base+"_full.png"),"full image")
            render(rgb,gt,poly,predictions,row,crop,OUT/(base+"_crop.png"),"target crop")
            top.append(dict(rank=index,**visible(row),**local,full_image=base+"_full.png",crop_image=base+"_crop.png",**provenance))
    save("all_candidates.csv",audited)
    save("top10_panels.csv",top)
    index=["# Early Fusion 단독 탐지 · 사후 정성 분석","",
           "기존 Holdout 확률맵과 동결 Threshold만 사용했다. Seed 43과 나머지 Seed 목록은 별도로 제공한다. "
           "전체 순위는 Early Fusion overlap ≥90%, 70–<90%, 50–<70%, 10–<50% 순이다. "
           "구간 안에서 5,000px 미만을 우선하고, Early Fusion과 두 경쟁 모델 중 높은 overlap의 차이 순으로 정렬했다. "
           "동률에서는 초소형, Early Fusion overlap, 면적, ID, Seed 순서로 결정했다. "
           "동일 Region이 여러 Seed에서 등장할 수 있다. 개별 사례는 모델 평균 성능의 근거로 해석하지 않는다.","",
           "세 모델은 동일 RGB, Binary GT 및 대상 Polygon을 공유한다. 각 모델의 운영점은 동결 기록을 따른다. "
           "비공개 RGB는 로컬 산출물에서만 사용한다.","",
           "| 순위 | Seed | Region | RGB / Early Fusion / S-SSA overlap | 전체 | 확대 |",
           "|---:|---:|---|---|---|---|"]
    for r in top:
        index.append(f"| {r['rank']} | {r['seed']} | {r['region_id']} | {r['rgb_overlap_pct']:.2f}% / "
                     f"{r['early_fusion_overlap_pct']:.2f}% / {r['sssa_overlap_pct']:.2f}% | "
                     f"[전체]({r['full_image']}) | [확대]({r['crop_image']}) |")
    (OUT/"README.md").write_text("\n".join(index)+"\n",encoding="utf-8")
    print("candidates",len(ordered),"repeated",sum(len(v)>1 for v in repeated.values()))


if __name__=="__main__":
    main()
