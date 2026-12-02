"""Phase 8-B sequential execution, Validation freeze and approved Holdout."""
import argparse
import hashlib
import importlib.metadata
import itertools
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from hyperparameter_search import (ROOT, MODELS, atomic, code_identity, data_preflight, lock, now,
                                   read, rows, sha, state_for, val_contract, verify_export,
                                   verify_training, worker)
from multiseed_holdout import authorize, build_assets, fixed_evaluate, holdout_ids
from multiseed_statistics import MODELS as MODEL_ORDER, PLAN, SEEDS

import numpy as np
sys.path.insert(0,str(ROOT/"common_evaluator"))
from assets import load_bundle, load_probability, match_maps
from engine import PROTOCOL, evaluate, versions

SOURCE=Path(__file__).resolve().parent
SETTINGS={"rgb":(2,20),"early_fusion":(2,20),"sssa":(1,30)}
ASSET_FILES=("asset_manifest.json","region_manifest.json","validation_pixels.npz")
NEW_RUN_BYTES=10*1024**3
EXPORT_BYTES=84*1572992


def matrix():
    for seed,model in itertools.product(SEEDS,MODEL_ORDER):
        gamma,epochs=SETTINGS[model]
        yield dict(model=model,seed=seed,trial=f"seed_{seed:03d}",lr="1e-4",gamma=gamma,
                   epochs=epochs,folder=f"{model}/seed_{seed:03d}")


def source_identity():
    return code_identity() | {name:sha(SOURCE/name) for name in
        ("build_train_weight_maps.py","multiseed.py","multiseed_holdout.py","multiseed_statistics.py")}


def save_fixed(path,data):
    if path.exists():
        if read(path)!=data:
            raise ValueError(f"Frozen configuration differs: {path}")
    else:
        atomic(path,data)


def data_row(model,seed,summary,regions,result_path):
    row=dict(model=model,seed=seed,result_path=result_path)
    for limit,tag in ((5000,"small"),(1000,"tiny")):
        bucket=[r for r in regions if int(r["area"])<limit]
        n=sum(r["detected"] in (True,"True") for r in bucket)
        row.update({tag+"_regions":len(bucket),tag+"_detected":n,tag+"_recall":n/len(bucket) if bucket else None})
    for key in ("region_recall","auspro","spro","iou","pixel_precision","pixel_recall","pixel_fpr",
                "regions","detected_regions","missed_regions","tp","fp","fn","tn"):
        row[key]=summary[key]
    return row


def verify_freeze(root,frozen):
    if (len(frozen["runs"])!=30 or [(r["seed"],r["model"]) for r in frozen["runs"]]!=
            [(r["seed"],r["model"]) for r in matrix()]):
        raise ValueError("Freeze requires all 30 completed runs in fixed order")
    if (frozen["plan_sha256"]!=sha(root/"statistical_plan.json")
            or frozen["config_sha256"]!=sha(root/"experiment_config.json")
            or frozen["protocol_sha256"]!=sha(ROOT/"common_evaluator/protocol.json")
            or frozen["code"]!=source_identity() or frozen["evaluator"]!=versions()["source_sha256"]):
        raise ValueError("Code, plan, protocol or evaluator changed after Freeze")
    for record,trial in zip(frozen["runs"],matrix(),strict=True):
        if any(record[k]!=trial[k] for k in ("model","seed","lr","gamma","epochs")):
            raise ValueError("Frozen run differs from trial")
        checkpoint=root/record["checkpoint"]
        summary=root/record["validation"]["result_path"]/"evaluation_summary.json"
        if (sha(checkpoint/"model.safetensors")!=record["weights_sha256"]
                or sha(checkpoint/"config.json")!=record["checkpoint_config_sha256"]
                or sha(checkpoint/"input_spec.json")!=record["input_spec_sha256"]
                or sha(summary)!=record["validation_summary_sha256"]
                or sha(summary.with_name("evaluation_manifest.json"))!=record["validation_manifest_sha256"]
                or sha(summary.with_name("per_region_metrics.csv"))!=record["validation_regions_sha256"]
                or sha(root/record["epochs_csv"])!=record["epochs_sha256"]
                or read(summary)["selected_threshold"]!=record["threshold"]):
            raise ValueError(f"Frozen threshold, weights or Validation changed: {trial['folder']}")


def validate_run(args,trial,plan,asset,bundle):
    folder=args.root/trial["folder"]
    folder.mkdir(parents=True,exist_ok=True)
    state=state_for(folder)
    status=folder/"status.json"
    if state["state"]=="pending":
        atomic(status,state)
    baseline=read(args.references/MODELS[trial["model"]]/"run_config.json")
    attempt=folder/f"attempt_{state['attempt']:03d}"
    def training():
        n=trial["epochs"]
        cfg,log=verify_training(attempt,trial,baseline,epochs=n,checkpoints=(n,),
            experiment=f"SF-MultiSeed-{trial['model']}-{trial['seed']}")
        if cfg["multiseed"]["seed"]!=trial["seed"] or cfg["multiseed"]["shuffle_generator_seed"]!=trial["seed"]:
            raise ValueError("Run RNG seed mismatch")
        if not all(len(r["train_order_sha256"])==64 for r in log):
            raise ValueError("Train order audit missing")
        return cfg,log
    def update(phase,**extra):
        state.update(state=phase,updated=now(),**extra)
        atomic(status,state)
    try:
        cfg,log=training()
    except (OSError,KeyError,ValueError):
        if state["state"] in ("validation_completed","frozen","test_exporting","test_completed","completed") or "validation_sha256" in state:
            raise
        i=state["attempt"]+1
        while (folder/f"attempt_{i:03d}").exists() or (folder/f"train_{i:03d}.log").exists():
            i+=1
        attempt=folder/f"attempt_{i:03d}"
        update("training",attempt=i)
        worker(args,trial,"train",attempt,folder/f"train_{i:03d}.log")
        cfg,log=training()
        update("trained")
    n=trial["epochs"]
    checkpoint=attempt/f"checkpoints/epoch_{n:03d}"
    out=attempt/"validation_evaluation"
    if out.exists():
        number=state["validation_export"]
        maps=attempt/f"val_export_{number:03d}"/"probabilities"
        export=verify_export(maps,checkpoint,plan["ids"],plan["val_hash"])
        if state.get("validation_sha256") and sha(out/"evaluation_manifest.json")!=state["validation_sha256"]:
            raise ValueError("Completed Validation manifest changed")
    else:
        number=1
        while (attempt/f"val_export_{number:03d}").exists():
            maps=attempt/f"val_export_{number:03d}"/"probabilities"
            try:
                export=verify_export(maps,checkpoint,plan["ids"],plan["val_hash"])
            except (OSError,KeyError,ValueError):
                number+=1
            else:
                break
        else:
            maps=attempt/f"val_export_{number:03d}"/"probabilities"
            maps.parent.mkdir()
            update("validation_exporting",validation_export=number)
            worker(args,trial,"export",maps,maps.parent/"export.log",checkpoint)
            export=verify_export(maps,checkpoint,plan["ids"],plan["val_hash"])
        update("validation_exporting",validation_export=number)
        with TemporaryDirectory(dir=attempt) as tmp:
            stage=Path(tmp)/"evaluation"
            evaluate(f"{trial['model']} seed {trial['seed']}",maps,args.assets,stage)
            stage.rename(out.resolve())
    man=read(out/"evaluation_manifest.json")
    if (man["asset"]!=asset or man["asset_manifest_sha256"]!=sha(args.assets/"asset_manifest.json")
            or man["protocol_sha256"]!=plan["protocol_sha256"] or man["evaluator"]["source_sha256"]!=plan["evaluator"]
            or any(man[k]!=export[k] for k in ("probability_maps","input_metadata_sha256"))):
        raise ValueError("Validation manifest differs from verified export or protocol")
    summary=read(out/"evaluation_summary.json")
    regions=rows(out/"per_region_metrics.csv")
    if (summary["images"]!=84 or summary["pixel_fpr"]>.02 or len(regions)!=242
            or {r["id"] for r in regions}!={r["id"] for r in bundle["regions"]}):
        raise ValueError("Validation metric contract not met")
    result=data_row(trial["model"],trial["seed"],summary,regions,out.relative_to(args.root).as_posix())
    if (result["small_regions"],result["tiny_regions"])!=(42,12):
        raise ValueError("Unexpected Validation size counts")
    if state["state"] not in ("frozen","test_exporting","test_completed","completed"):
        update("validation_completed",validation_sha256=sha(out/"evaluation_manifest.json"))
    return dict(**trial,checkpoint=checkpoint.relative_to(args.root).as_posix(),weights_sha256=export["weights_sha256"],
        checkpoint_config_sha256=export["config_sha256"],input_spec_sha256=export["input_spec_sha256"],
        input_spec=read(checkpoint/"input_spec.json"),threshold=summary["selected_threshold"],
        validation_summary_sha256=sha(out/"evaluation_summary.json"),
        validation_manifest_sha256=sha(out/"evaluation_manifest.json"),validation=result,
        validation_regions_sha256=sha(out/"per_region_metrics.csv"),epochs_sha256=sha(attempt/"epochs.csv"),
        epochs_csv=(attempt/"epochs.csv").relative_to(args.root).as_posix(),runtime=cfg,
        train_order=[r["train_order_sha256"] for r in log])


def freeze(args,plan,asset,runs):
    for seed in SEEDS:
        orders=[r["train_order"][:20] for r in runs if r["seed"]==seed]
        if len(orders)!=3 or orders[0]!=orders[1] or orders[0]!=orders[2]:
            raise ValueError(f"Actual shared 20-Epoch sample order differs for seed {seed}")
    means={m:[float(np.mean([r["validation"][k] for r in runs if r["model"]==m]))
              for k in ("small_recall","region_recall","auspro")] for m in MODEL_ORDER}
    body=dict(runs=runs,representative=max(MODEL_ORDER,key=means.get),validation_means=means,
              validation_assets=asset,validation_hashes=plan["validation_hashes"],protocol_sha256=plan["protocol_sha256"],
              split_sha256=asset["split_sha256"],plan_sha256=sha(args.root/"statistical_plan.json"),
              config_sha256=sha(args.root/"experiment_config.json"),code=plan["code"],evaluator=plan["evaluator"])
    path=args.root/"frozen_manifest.json"
    save_fixed(path,body)
    verify_freeze(args.root,body)
    seal=sha(path)
    save_fixed(args.root/"freeze_seal.json",dict(sha256=seal))
    for r in runs:
        folder=args.root/r["folder"]
        state=state_for(folder)
        if state["state"]=="validation_completed":
            atomic(folder/"status.json",dict(state,state="frozen"))
    return seal,body


def test_run(args,record,seal,bundle,pixels,asset_hash):
    folder=args.root/record["folder"]
    state=state_for(folder)
    status=folder/"status.json"
    result=folder/"holdout_result.json"
    number=1
    while (folder/f"test_export_{number:03d}").exists():
        if (folder/f"test_export_{number:03d}"/"probabilities/export_manifest.json").is_file():
            break
        number+=1
    location=folder/f"test_export_{number:03d}"
    maps=location/"probabilities"
    if not maps.exists():
        location.mkdir(exist_ok=False)
        atomic(status,dict(state,state="test_exporting",updated=now()))
        with (location/"export.log").open("xb") as log:
            subprocess.run([sys.executable,"-B",str(SOURCE/"multiseed_holdout.py"),"--root",str(args.root),
                "--split",str(args.split),"--npz-dir",str(args.test_npz),"--model",record["model"],"--seed",str(record["seed"]),
                "--freeze-sha",seal,"--test-approved","--out",str(maps)],stdout=log,stderr=subprocess.STDOUT,check=True)
    meta=read(maps/"export_manifest.json")
    matched=match_maps(maps,bundle["images"])
    if (meta["freeze_sha256"]!=seal or meta["weights_sha256"]!=record["weights_sha256"]
            or set(meta["npz"])!=matched.keys() or set(meta["maps"])!=matched.keys()
            or any(sha(p)!=meta["maps"][n] for n,p in matched.items())):
        raise ValueError("Holdout export does not match frozen checkpoint and IDs")
    if result.exists():
        body=read(result)
        if (body["freeze_sha256"]!=seal or body["threshold"]!=record["threshold"]
                or body["assets_sha256"]!=asset_hash or body["export_manifest_sha256"]!=sha(maps/"export_manifest.json")
                or (state.get("test_result_sha256") and state["test_result_sha256"]!=sha(result))):
            raise ValueError("Existing Holdout result changed")
    else:
        body=fixed_evaluate(maps,bundle,pixels,record["threshold"])
        body.update(freeze_sha256=seal,threshold=record["threshold"],assets_sha256=asset_hash,
                    export_manifest_sha256=sha(maps/"export_manifest.json"),test_npz_sha256=meta["npz"])
        atomic(result,body)
    atomic(status,dict(state,state="completed" if state["state"]=="completed" else "test_completed",
                       test_result_sha256=sha(result),updated=now()))
    return data_row(record["model"],record["seed"],body["metrics"],body["regions"],result.relative_to(args.root).as_posix()),body["test_npz_sha256"]


def publish(root,name,splits,frozen):
    from multiseed_statistics import report
    target=root/name
    inputs=dict(freeze_sha256=sha(root/"frozen_manifest.json"),splits={k:[
        sha(root/r["result_path"]/ "evaluation_summary.json") if k=="validation" else sha(root/r["result_path"])
        for r in values] for k,values in splits.items()})
    if target.exists():
        if read(target/"report_inputs.json")!=inputs:
            raise ValueError("Report inputs differ from persisted analysis")
        return
    with TemporaryDirectory(dir=root) as tmp:
        stage=Path(tmp)/"analysis"
        report(root,stage,splits,frozen)
        atomic(stage/"report_inputs.json",inputs)
        stage.rename(target.resolve())


def run(args):
    root=args.root
    root.mkdir(parents=True,exist_ok=True)
    with lock(root/"pipeline.lock"):
        with lock(root/"worker.lock"):
            pass
        if args.dry_run:
            from test_multiseed import synthetic
            synthetic(root)
            return
        deps={name:importlib.metadata.version(name) for name in ("numpy","Pillow","scipy","matplotlib","torch","transformers","safetensors")}
        asset,bundle,_=load_bundle(args.assets)
        ids,val_hash=val_contract(args.split)
        if ids!=sorted(r["filename"] for r in bundle["images"]):
            raise ValueError("Split and Validation asset IDs differ")
        validation_hashes={name:sha(args.assets/name) for name in ASSET_FILES}
        if not (root/"frozen_manifest.json").exists():
            unfinished=sum("validation_sha256" not in state_for(root/t["folder"]) for t in matrix())
            needed=NEW_RUN_BYTES if unfinished==30 else unfinished*(EXPORT_BYTES+16*1024**2)+1024**3
            if shutil.disk_usage(root).free<needed:
                raise ValueError(f"Need {needed:,} bytes free for remaining Validation work")
        plan=dict(matrix=list(matrix()),versions=deps,ids=ids,val_hash=val_hash,code=source_identity(),
                  protocol_sha256=sha(ROOT/"common_evaluator/protocol.json"),evaluator=versions()["source_sha256"],
                  references={name:sha(args.references/name/"run_config.json") for name in MODELS.values()},
                  validation_hashes=validation_hashes)
        save_fixed(root/"statistical_plan.json",PLAN)
        save_fixed(root/"experiment_config.json",plan)
        if args.action=="preflight":
            if (root/"frozen_manifest.json").exists():
                raise ValueError("Frozen workspace cannot be preflighted again")
            stage=root/"preflight"
            stage.mkdir(exist_ok=True)
            atomic(stage/"passed.json",dict(state="running"))
            git=dict(revision=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
                     dirty=bool(subprocess.check_output(["git","status","--porcelain"],cwd=ROOT).strip()))
            atomic(stage/f"environment_{now().replace(':','-')}.json",dict(
                git=git,python=sys.version,executable=sys.executable,versions=deps,validation_hashes=validation_hashes,
                protocol_sha256=plan["protocol_sha256"],code=plan["code"],free_bytes=shutil.disk_usage(root).free))
            fingerprints=data_preflight(args)
            for trial in itertools.islice(matrix(),3):
                worker(args,trial,"smoke",stage,stage/f"{trial['model']}_{now().replace(':','-')}.log")
            atomic(stage/"passed.json",dict(config_sha256=sha(root/"experiment_config.json"),fingerprints=fingerprints,ended=now()))
            return
        if not args.approved or read(root/"preflight/passed.json").get("config_sha256")!=sha(root/"experiment_config.json"):
            raise PermissionError("Training requires approval and a matching successful preflight")
        atomic(root/"execution.json",dict(state="running",pid=os.getpid(),started=now(),test_approved=args.test_approved))
        current=None
        try:
            if (root/"frozen_manifest.json").exists():
                seal_file=root/"freeze_seal.json"
                if not seal_file.exists():
                    # A crash can occur after the atomic manifest write and before sealing.
                    existing=read(root/"frozen_manifest.json")
                    verify_freeze(root,existing)
                    save_fixed(seal_file,dict(sha256=sha(root/"frozen_manifest.json")))
                if sha(root/"frozen_manifest.json")!=read(seal_file)["sha256"]:
                    raise ValueError("Frozen Manifest changed")
                verify_freeze(root,read(root/"frozen_manifest.json"))
            runs=[]
            for trial in matrix():
                current=trial
                print(f"Validation pipeline: {trial['folder']}",flush=True)
                runs.append(validate_run(args,trial,plan,asset,bundle))
            seal,frozen=freeze(args,plan,asset,runs)
            splits={"validation":[r["validation"] for r in runs]}
            publish(root,"validation_analysis",splits,frozen)
            if not args.test_approved:
                atomic(root/"execution.json",dict(state="frozen",freeze_sha256=seal,ended=now()))
                return
            frozen=authorize(root,seal,args.test_approved)
            if not all((args.test_npz,args.test_masks,args.test_annotations)):
                raise ValueError("Holdout requires --test-npz, --test-masks and --test-annotations")
            unfinished=sum(not (root/r["folder"]/"holdout_result.json").exists() for r in runs)
            if unfinished and shutil.disk_usage(root).free<unfinished*EXPORT_BYTES+512*1024**2:
                raise ValueError("Insufficient disk for remaining Holdout exports and reports")
            selected=holdout_ids(args.split,frozen["split_sha256"])
            pack=root/"holdout_assets"
            if not pack.exists():
                build_assets(selected,args.test_masks,args.test_annotations,pack,frozen)
            meta=read(pack/"asset_manifest.json")
            if (meta["split"]!="test" or meta["split_sha256"]!=frozen["split_sha256"]
                    or meta["polygon_csv_sha256"]!=frozen["validation_assets"]["polygon_csv_sha256"]
                    or any(sha(pack/name)!=meta[name] for name in ("regions.json","pixels.npz"))):
                raise ValueError("Holdout assets changed")
            test_bundle=read(pack/"regions.json")
            save_fixed(root/"holdout_assets_seal.json",dict(freeze_sha256=seal,manifest_sha256=sha(pack/"asset_manifest.json")))
            if sorted(r["filename"] for r in test_bundle["images"])!=sorted(r["filename"] for r in selected.values()):
                raise ValueError("Holdout asset IDs changed")
            splits["test"]=[]
            source=None
            with np.load(pack/"pixels.npz",allow_pickle=False) as pixels:
                for record in runs:
                    current=record
                    result,fingerprint=test_run(args,record,seal,test_bundle,pixels,sha(pack/"asset_manifest.json"))
                    if source is not None and source!=fingerprint:
                        raise ValueError("Holdout NPZ fingerprints differ across runs")
                    source=fingerprint
                    splits["test"].append(result)
            publish(root,"statistical_analysis",splits,frozen)
            for record in runs:
                folder=root/record["folder"]
                atomic(folder/"status.json",dict(state_for(folder),state="completed"))
            atomic(root/"execution.json",dict(state="completed",freeze_sha256=seal,ended=now()))
        except (Exception,KeyboardInterrupt) as exc:
            label=current["folder"] if current else None
            if label and (root/label).exists():
                folder=root/label
                previous=state_for(folder)
                if previous["state"]!="completed":
                    failed=dict(previous,state="failed",failure_stage=previous["state"],error=repr(exc),ended=now())
                    atomic(folder/f"failure_{now().replace(':','-')}.json",failed)
                    atomic(folder/"status.json",failed)
            atomic(root/"execution.json",dict(state="failed",run=label,error=repr(exc),ended=now()))
            raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","preflight","run","status"))
    defaults=dict(root="runs/segformer/multiseed",references="runs/segformer",split="SegFormer/data_split.csv",
        npz_dir="data/multimodal/images",masks="data/data_processed/masks",val_masks="data/data_processed/masks",
        assets="runs/common_evaluation/validation_assets",test_npz=None,test_masks=None,test_annotations=None)
    for key,value in defaults.items():
        parser.add_argument("--"+key.replace("_","-"),type=Path,default=ROOT/value if value else None)
    for flag in ("approved","test-approved","dry-run"):
        parser.add_argument("--"+flag,action="store_true")
    args=parser.parse_args()
    if args.action=="plan":
        import json
        print(json.dumps(dict(runs=list(matrix()),epochs=sum(r["epochs"] for r in matrix()),statistical_plan=PLAN,
                              validation_maps=2520,test_maps=2520),indent=2))
    elif args.action=="status":
        for trial in matrix():
            folder=args.root/trial["folder"]
            state=state_for(folder)
            history=folder/f"attempt_{state['attempt']:03d}"/"epochs.csv"
            print(trial["folder"],state["state"],f"epoch={len(rows(history)) if history.exists() else 0}",state.get("error",""))
    else:
        if args.dry_run and args.test_approved:
            parser.error("Synthetic dry-run does not accept Test approval")
        if args.action=="run" and not (args.approved or args.dry_run):
            parser.error("Use --approved after preflight review")
        run(args)


if __name__=="__main__":
    main()
