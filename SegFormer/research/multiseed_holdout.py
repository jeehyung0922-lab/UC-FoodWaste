"""Approved holdout adapter for Common Evaluator v0.1's rasterizer and metric primitives."""
import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from hyperparameter_search import ROOT, atomic, lock, read, rows, sha

sys.path.insert(0,str(ROOT/"common_evaluator"))
from assets import HW, LABELS, normalized_split, rasterize, read_val_annotations, load_probability, match_maps
from engine import PROTOCOL
from metrics import auspro, pixel_metrics, region_metric, sweep, sweep_regions


def authorize(root, expected, approved):
    if not approved:
        raise PermissionError("Holdout requires explicit Test approval")
    if sha(root/"frozen_manifest.json")!=expected or read(root/"freeze_seal.json")["sha256"]!=expected:
        raise ValueError("Frozen Manifest changed")
    frozen=read(root/"frozen_manifest.json")
    from multiseed import verify_freeze
    verify_freeze(root,frozen)
    return frozen


def holdout_ids(split, expected_split):
    if normalized_split(split)!=expected_split:
        raise ValueError("Fixed split hash changed")
    selected={int(r["image_id"]):r for r in rows(split) if r["split"]=="test"}
    if len(selected)!=84 or len({r["filename"] for r in selected.values()})!=84:
        raise ValueError("Expected fixed Holdout 84 images")
    return selected


def build_assets(selected, masks, annotations, out, frozen):
    from PIL import Image
    with TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/"bundle"
        stage.mkdir()
        polygon_sha=sha(annotations)
        if polygon_sha!=frozen["validation_assets"]["polygon_csv_sha256"]:
            raise ValueError("Use the same official annotation CSV as for Validation")
        polygons=read_val_annotations(annotations,selected)
        arrays,images,regions,audit=[],[],[],[]
        for identifier,row in sorted(selected.items()):
            name=row["filename"]
            with Image.open(masks/(name+".png")) as image:
                if image.size==(1536,1024):
                    image=image.resize(HW[::-1],Image.Resampling.NEAREST)
                mask=np.asarray(image)
            if mask.shape!=HW or not np.isin(mask,[0,1,255]).all():
                raise ValueError(f"Invalid Holdout binary GT: {name}")
            gt=(mask!=0).ravel()
            if bool(gt.any())!=(row["has_contaminant"]=="1"):
                raise ValueError(f"GT foreground disagrees with fixed split at {name}")
            union=np.zeros_like(gt)
            arrays.append(("g_"+name,np.flatnonzero(gt).astype(np.int32)))
            images.append(dict(id=identifier,filename=name,group=row["group"]))
            for index,obj in enumerate(polygons[name],1):
                rid=f"{name}:p{index:03d}"
                if obj["Label"] not in LABELS:
                    raise ValueError(f"Unknown polygon label at {rid}")
                area=rasterize(obj["Points"],rid)
                if not gt[area].any():
                    raise ValueError(f"Polygon and GT have zero overlap: {rid}")
                key=f"r_{len(regions)}"
                arrays.append((key,area))
                union[area]=True
                regions.append(dict(id=rid,filename=name,label=obj["Label"],key=key,area=len(area)))
            if bool(union.any())!=bool(gt.any()):
                raise ValueError(f"Polygon/GT emptiness differs at {name}")
            audit.append(dict(filename=name,xor=int(np.count_nonzero(gt^union))))
        atomic(stage/"regions.json",dict(images=images,regions=regions,polygon_gt_audit=audit))
        np.savez_compressed(stage/"pixels.npz",**dict(arrays))
        atomic(stage/"asset_manifest.json",dict(split="test",split_sha256=frozen["split_sha256"],
            polygon_csv_sha256=polygon_sha,rasterization=frozen["validation_assets"]["rasterization"],
            **{p.name:sha(p) for p in (stage/"regions.json",stage/"pixels.npz")}))
        stage.rename(out.resolve())


def fixed_evaluate(maps,bundle,pixels,threshold):
    """Evaluate the frozen operating point and a descriptive curve without selecting a threshold."""
    candidates=np.r_[np.linspace(0,1,1001,dtype=np.float32),np.nextafter(np.float32(1),np.float32(2))]
    grid=np.r_[candidates,np.float32(threshold)]
    counts,details,image_groups=[],[],[]
    matched=match_maps(maps,bundle["images"])
    for image in bundle["images"]:
        name=image["filename"]
        regions=[r for r in bundle["regions"] if r["filename"]==name]
        confusion,hits=sweep(load_probability(matched[name]),pixels["g_"+name],[pixels[r["key"]] for r in regions],grid)
        counts.append(confusion)
        image_groups.append(image["group"])
        details.extend((dict(r,group=image["group"]),h) for r,h in zip(regions,hits,strict=True))
    totals=np.sum(counts,axis=0)
    def aggregate(selected,confusion):
        areas=np.array([r["area"] for r,h in selected],dtype=np.int64)
        hits=np.array([h for r,h in selected],dtype=np.int64).reshape(len(selected),len(grid))
        detected,recall,spro=region_metric(hits[:,-1],areas)
        ds,ss=sweep_regions(hits[:,:-1],areas,candidates)
        negatives=confusion[:-1,1]+confusion[:-1,3]
        fpr=np.divide(confusion[:-1,1],negatives,out=np.full(len(candidates),np.nan),where=negatives>0)
        curve=[dict(pixel_fpr=x,region_recall=y/len(areas)) for x,y in zip(fpr.tolist(),ds.tolist())] if len(areas) else []
        return dict(**pixel_metrics(*confusion[-1]),region_recall=recall,spro=spro,auspro=auspro(fpr,ss,.02),
                    regions=len(areas),detected_regions=detected,missed_regions=len(areas)-detected),curve
    overall,curve=aggregate(details,totals)
    by_region=[dict(r,overlap_px=int(h[-1]),detected=int(h[-1])*10>=r["area"]) for r,h in details]
    groups={}
    for g in "ABCD":
        group_counts=[c for c,k in zip(counts,image_groups) if k==g]
        if group_counts:
            groups[g]=aggregate([(r,h) for r,h in details if r["group"]==g],np.sum(group_counts,axis=0))[0]
    breakdown=[]
    for tag,subset in [
        *(("size", [r for r in by_region if r["area"]>=lo and (hi is None or r["area"]<hi)])
          for lo,hi in zip(PROTOCOL["size_edges_px"],[*PROTOCOL["size_edges_px"][1:],None])),
        *(("material:"+label,[r for r in by_region if r["label"]==label])
          for label in sorted({r["label"] for r in by_region})),
    ]:
        detected,recall,spro=region_metric(np.asarray([r["overlap_px"] for r in subset],dtype=np.int64),
                                           np.asarray([r["area"] for r in subset],dtype=np.int64))
        breakdown.append(dict(category=tag,regions=len(subset),detected_regions=detected,region_recall=recall,spro=spro))
    for bucket,lo,hi in zip(breakdown,PROTOCOL["size_edges_px"],[*PROTOCOL["size_edges_px"][1:],None]):
        bucket.update(min_area_px=lo,max_area_exclusive_px=hi)
    return dict(metrics=overall,curve=curve,groups=groups,regions=by_region,breakdown=breakdown)


def export(args,frozen):
    import torch
    from torch.utils.data import DataLoader
    from dataset import SensorInputs
    from early_fusion import configure_inputs
    from segformer import Samples, aligned_logits, read_export_checkpoint, LABELS, check_b0
    from sssa_model import SSSASegFormer
    record=next(r for r in frozen["runs"] if r["model"]==args.model and r["seed"]==args.seed)
    checkpoint=args.root/record["checkpoint"]
    names=sorted(r["filename"] for r in holdout_ids(args.split,frozen["split_sha256"]).values())
    configure_inputs(args)
    if args.model!="sssa":
        if args.model=="rgb":
            args.msi_bands=args.thermal_bands=None
        model,dataset,spec=read_export_checkpoint(checkpoint,args,names)
    else:
        spec=read(checkpoint/"input_spec.json")
        inputs=SensorInputs(args,spec["modalities"],names)
        dataset=Samples(inputs,names,spec["normalization"])
        model=SSSASegFormer.from_pretrained(checkpoint)
        check_b0(model.config)
        if model.config.label2id!=LABELS or model.config.num_channels!=dataset.num_channels:
            raise ValueError("Unexpected Holdout model contract")
    if dataset.inputs.source_info()!=spec["sources"]:
        raise ValueError("Holdout input bands differ from the frozen preprocessing")
    model.float().cuda().eval()
    with torch.inference_mode(), TemporaryDirectory(dir=args.out.parent) as tmp:
        stage=Path(tmp)/"probabilities"
        stage.mkdir()
        seen=[]
        for x,ids in DataLoader(dataset,batch_size=2,num_workers=0):
            mapped=aligned_logits(model,x.cuda()).softmax(dim=1)[:,1].cpu().numpy()
            for name,probability in zip(ids,mapped,strict=True):
                if probability.shape!=HW or probability.dtype!=np.float32 or not np.isfinite(probability).all() or probability.min()<0 or probability.max()>1:
                    raise ValueError(f"Invalid Holdout map at {name}")
                np.save(stage/(name+".npy"),probability,allow_pickle=False)
            seen.extend(ids)
        if seen!=names:
            raise ValueError("Holdout export IDs differ from fixed split")
        atomic(stage/"export_manifest.json",dict(freeze_sha256=args.freeze_sha,weights_sha256=record["weights_sha256"],
            sources=spec["sources"],normalization=spec["normalization"],dtype="float32",shape=list(HW),
            npz={n:sha(dataset.inputs.packed_files[n]) for n in names},
            maps={n:sha(stage/(n+".npy")) for n in names}))
        stage.rename(args.out.resolve())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("root","split","npz-dir","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--model",required=True,choices=("rgb","early_fusion","sssa"))
    parser.add_argument("--seed",required=True,type=int)
    parser.add_argument("--freeze-sha",required=True)
    parser.add_argument("--test-approved",action="store_true")
    args=parser.parse_args()
    with lock(args.root/"worker.lock"):
        frozen=authorize(args.root,args.freeze_sha,args.test_approved)
        export(args,frozen)
