"""Compare Phase 8 Validation evaluations across hosts without GPU inference."""
import argparse
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from hyperparameter_search import ROOT, atomic, candidate_path, read, rows, sha
from multiseed_holdout import fixed_evaluate

sys.path.insert(0,str(ROOT/"common_evaluator"))
from assets import load_bundle
from engine import evaluate

CASES=(("rgb","H08",20),("early_fusion","H08",20),("sssa","H07",30))
EXACT=("selected_threshold","images","regions","detected_regions","missed_regions","tp","fp","fn","tn")
FLOAT=("region_recall","spro","auspro","iou","dice","pixel_accuracy","pixel_fpr","pixel_precision","pixel_recall")
TOLERANCE=1e-12


def compare(a,b,where):
    for k in EXACT:
        if a[k]!=b[k]:
            raise ValueError(f"{where}: {k} differs: {a[k]} vs {b[k]}")
    for k in FLOAT:
        x,y=a[k],b[k]
        if (x is None or y is None) and x is y:
            continue
        if x is None or y is None or not math.isclose(x,y,rel_tol=0,abs_tol=TOLERANCE):
            raise ValueError(f"{where}: {k} differs: {x} vs {y}")


def check(args):
    asset,bundle,pixels=load_bundle(args.assets)
    plan=read(args.phase8/"search_config.json")
    search=read(args.phase8/"search_manifest.json")
    if search["config_sha256"]!=sha(args.phase8/"search_config.json") or plan["split_sha256_lf"]!=asset["split_sha256"]:
        raise ValueError("Unexpected Validation split or search manifest")
    peer=read(args.against) if args.against else None
    output=dict(atol=TOLERANCE,candidates={})
    for model,trial,epoch in CASES:
        fields=next(r for r in plan["trials"] if (r["model"],r["trial"])==(model,trial))
        item=search["trials"][plan["trials"].index(fields)]
        address=item["trial"] if isinstance(item["trial"],dict) else {key:item[key] for key in fields}
        if address!=fields:
            raise ValueError("Manifest trial does not match search config")
        saved=item["exports"][str(epoch)]
        path=candidate_path(args.phase8/fields["folder"]/f"attempt_{item['attempt']:03d}",epoch,saved["version"])
        label=f"{model}/{trial}/epoch_{epoch:03d}"
        with TemporaryDirectory() as tmp:
            out=Path(tmp)/"evaluation"
            summary=evaluate(label,path,args.assets,out)
            provenance=read(out/"evaluation_manifest.json")
            if any(provenance[k]!=saved["manifest"][k] for k in ("probability_maps","input_metadata_sha256")):
                raise ValueError(f"{label}: Validation maps differ from the server export manifest")
            with np.load(pixels,allow_pickle=False) as archive:
                frozen=fixed_evaluate(path,bundle,archive,summary["selected_threshold"])
            fixed=dict(frozen["metrics"],images=len(bundle["images"]),selected_threshold=summary["selected_threshold"])
            compare(summary,fixed,label+" / Holdout adapter")
            expected={r["id"]:(r["detected"]=="True",int(r["overlap_px"]),int(r["area"])) for r in rows(out/"per_region_metrics.csv")}
            actual={r["id"]:(r["detected"],r["overlap_px"],r["area"]) for r in frozen["regions"]}
            if expected!=actual or len(expected)!=242:
                raise ValueError(f"{label}: Polygon detection, overlap or areas differ")
            strata={}
            for k,max_area,denominator in (("small",5000,42),("ultra_small",1000,12)):
                group=[r[0] for r in expected.values() if r[2]<max_area]
                if len(group)!=denominator:
                    raise ValueError(f"{label}: unexpected {k} size")
                strata[k]=dict(detected=sum(group),regions=len(group),recall=sum(group)/len(group))
            contract={k:provenance[k] for k in ("asset","asset_manifest_sha256","protocol_sha256","probability_maps","input_metadata_sha256")}
            contract["source_sha256"]=provenance["evaluator"]["source_sha256"]
            record=dict(summary={k:summary[k] for k in (*EXACT,*FLOAT)},contract=contract,strata=strata)
            if peer:
                other=peer["candidates"][label]
                if other["contract"]!=contract or other["strata"]!=strata:
                    raise ValueError(f"{label}: inputs, evaluator source or sizes differ between hosts")
                compare(summary,other["summary"],label+" / other host")
            output["candidates"][label]=record
            print(f"PASS {label}: threshold={summary['selected_threshold']}, regions={summary['detected_regions']}, AUsPRO={summary['auspro']:.9f}")
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(args.out,output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("phase8","assets","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--against",type=Path)
    check(parser.parse_args())
