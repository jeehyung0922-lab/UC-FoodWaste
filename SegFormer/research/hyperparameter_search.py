"""Sequential, restartable Phase 8 server grid. The evaluator runs separately."""
import argparse
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
MODELS={"rgb":"SF-RGB-T02","early_fusion":"SF-MM-M01","sssa":"SF-MM-M02"}
EPOCHS=(10,20,30)
SHAPE=(512,768)
STATES=("pending","training","trained","exporting","completed","failed")


def grid():
    for model in MODELS:
        for i,(lr,gamma) in enumerate(itertools.product(("3e-5","6e-5","1e-4"),(1,2,3)),1):
            trial=f"H{i:02d}"
            yield dict(model=model,trial=trial,lr=lr,gamma=gamma,folder=f"{model}/{trial}_lr_{lr}_gamma_{gamma}")


def now():
    return datetime.now(timezone.utc).isoformat()


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def atomic(p,data):
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(p)


@contextmanager
def lock(path):
    with path.open("a+b",buffering=0) as f:
        if os.name=="nt":
            import msvcrt
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as exc:
                raise RuntimeError(f"Another Phase 8 process owns {path}") from exc
        else:
            import fcntl
            try:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another Phase 8 process owns {path}") from exc
        yield


def val_contract(split):
    values=rows(split)
    ids=sorted(r["filename"] for r in values if r["split"]=="val")
    if len(ids)!=84 or len(set(ids))!=84 or sum(r["split"]=="train" for r in values)!=374:
        raise ValueError("Expected fixed Train 374 and Validation 84")
    return ids,hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()


def verify_training(attempt,trial,baseline,*,epochs=30,checkpoints=EPOCHS,experiment=None):
    cfg=read(attempt/"run_config.json")
    if (cfg["experiment"]!=(experiment or f"SF-HPO-{trial['model']}-{trial['trial']}")
            or cfg["search_trial"]!=trial["trial"] or cfg["epochs"]!=epochs or cfg["gamma"]!=trial["gamma"]
            or cfg["search_learning_rate"]!=float(trial["lr"])
            or cfg["optimizer_initial_state"]!="empty" or cfg["loss"]!="focal-dice"):
        raise ValueError("Training settings do not match the trial")
    for key in ("controls","initial_state","data_sha256","split_sha256_lf","normalization_manifest_sha256",
                "alpha_fp","beta_fn","smoothing","weight_map_manifest_sha256","python","torch","cuda","transformers","gpu"):
        if cfg.get(key)!=baseline.get(key):
            raise ValueError(f"Training provenance differs from reference: {key}")
    log=rows(attempt/"epochs.csv")
    if [int(r["epoch"]) for r in log]!=list(range(1,epochs+1)):
        raise ValueError(f"Expected {epochs} consecutive Epoch records")
    for row in log:
        n=int(row["epoch"])
        if float(row["learning_rate"])!=float(trial["lr"]) or not all(
            math.isfinite(float(row[k])) for k in ("train_loss","val_loss","train_seconds","val_seconds","train_peak_allocated_bytes")
        ):
            raise ValueError(f"Invalid training record in Epoch {n}")
        checkpoint=f"checkpoints/epoch_{n:03d}" if n in checkpoints else ""
        if row["checkpoint"]!=checkpoint or bool(row["checkpoint_sha256"])!=bool(checkpoint):
            raise ValueError(f"Unexpected checkpoint record at Epoch {n}")
        if checkpoint:
            ck=attempt/checkpoint
            spec=read(ck/"input_spec.json")
            if row["checkpoint_sha256"]!=sha(ck/"model.safetensors") or row["checkpoint_sha256"]!=spec["weights_sha256"]:
                raise ValueError(f"Invalid weights in Epoch {n}")
            if spec["split_sha256_lf"]!=cfg["split_sha256_lf"] or spec["modalities"]!=cfg["controls"]["modalities"]:
                raise ValueError(f"Invalid checkpoint input spec in Epoch {n}")
    return cfg,log


def verify_export(folder,checkpoint,ids,val_hash):
    import numpy as np
    meta=read(folder/"input_metadata.json")
    spec=read(checkpoint/"input_spec.json")
    for key in ("weights_sha256","validation_ids_sha256","sources","modalities"):
        if key not in meta or meta[key]!=spec[key]:
            raise ValueError(f"Export provenance mismatch: {key}")
    if (meta["validation_ids_sha256"]!=val_hash or meta["positive_class"]!="Contaminant"
            or meta["grid"]!="ucfw-val-512x768-aligned" or meta["thresholded"] is not False
            or meta["quantity"]!="probability"):
        raise ValueError("Export metadata differs from fixed Validation")
    if "input_npz_sha256" in meta and meta["input_npz_sha256"]!=spec["validation_npz_sha256"]:
        raise ValueError("Export NPZ fingerprint differs from training")
    if "config_sha256" in meta and (meta["config_sha256"]!=sha(checkpoint/"config.json")
            or meta["input_spec_sha256"]!=sha(checkpoint/"input_spec.json") or meta["mode"]!="full"):
        raise ValueError("Invalid full export checkpoint metadata")
    if set(p.name for p in folder.glob("*.npy"))!={n+".npy" for n in ids}:
        raise ValueError("Missing or unexpected Validation maps")
    maps={}
    for name in ids:
        p=folder/(name+".npy")
        a=np.load(p,allow_pickle=False)
        if a.shape!=SHAPE or a.dtype!=np.float32 or not np.isfinite(a).all() or a.min()<0 or a.max()>1 or not ((a>0)&(a<1)).any():
            raise ValueError(f"Invalid probability map: {p}")
        maps[name]={"file":p.name,"sha256":sha(p)}
    return dict(weights_sha256=spec["weights_sha256"],input_metadata_sha256=sha(folder/"input_metadata.json"),
                config_sha256=sha(checkpoint/"config.json"),input_spec_sha256=sha(checkpoint/"input_spec.json"),
                probability_maps=maps)


def candidate_path(attempt,epoch,version):
    return attempt/"evaluation"/f"epoch_{epoch:03d}"/f"export_{version:03d}"/"probabilities"


def command(args,trial,action,out,ck=None):
    cmd=[sys.executable,"-B",str(Path(__file__).with_name("hyperparameter_worker.py")),action]
    options={k:trial[k] for k in ("model","trial","lr","gamma")}
    if "seed" in trial:
        options["multiseed_seed"]=trial["seed"]
    for k in ("references","split","npz_dir","masks","val_masks"):
        options[k]=getattr(args,k)
    options["out"]=out
    if ck:
        options["checkpoint"]=ck
    return cmd+[part for k,v in options.items() for part in ("--"+k.replace("_","-"),str(v))]


def worker(args,trial,action,out,log,ck=None):
    # The independent worker process holds this lock even if the orchestrator stops.
    cmd=[*command(args,trial,action,out,ck),"--worker-lock",str(args.root/"worker.lock")]
    with log.open("xb") as f:
        subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)


def disk_estimate(ref):
    map_sample=next((ref/"SF-MM-M01/evaluation/epoch_020/probabilities").glob("*.npy"))
    map_bytes=map_sample.stat().st_size
    checkpoint_bytes={}
    for key,model in MODELS.items():
        folder=ref/model/"checkpoints/epoch_020"
        checkpoint_bytes[key]=sum((folder/n).stat().st_size for n in ("model.safetensors","config.json","input_spec.json"))
    per={k:math.ceil(1.10*(252*map_bytes+3*v)) for k,v in checkpoint_bytes.items()}
    return dict(map_bytes=map_bytes,checkpoint_bytes=checkpoint_bytes,per_trial_bytes=per,
                full_search_bytes=9*sum(per.values()),fixed_headroom_bytes=1024**3)


def data_preflight(args):
    sys.path.insert(0,str(ROOT/"SegFormer"))
    from dataset import TrainingMasks, split_ids
    from build_train_weight_maps import mask_digest
    split=split_ids(args.split)
    results={}
    for key,dirname in (("train",args.masks),("val",args.val_masks)):
        ids=split[key] if key=="train" else sorted(split[key])
        masks=TrainingMasks(dirname,ids)
        try:
            acc=hashlib.sha256()
            for name in ids:
                acc.update(f"{name}:{sha(args.npz_dir/(name+'.npz'))}:{mask_digest(masks.read(name))}\n".encode())
        finally:
            masks.close()
        results[key]=acc.hexdigest()
    for name in MODELS.values():
        if read(args.references/name/"run_config.json")["data_sha256"]!=results:
            raise ValueError(f"Data or GT fingerprints differ from {name}")
    return results


def code_identity():
    names=("train_rgb_loss.py","early_fusion.py","sssa_experiment.py","sssa_model.py","sssa_stem.py",
           "losses.py","hyperparameter_worker.py","hyperparameter_search.py")
    return {name:sha(Path(__file__).with_name(name)) for name in names} | {
        name:sha(ROOT/"SegFormer"/name) for name in ("segformer.py","dataset.py")}


def state_for(folder):
    path=folder/"status.json"
    return read(path) if path.exists() else dict(state="pending",attempt=0)


def run_trial(args,trial,baseline,ids,val_hash,status):
    folder=args.root/trial["folder"]
    folder.mkdir(parents=True,exist_ok=True)
    attempt=folder/f"attempt_{status['attempt']:03d}"
    path=folder/"status.json"
    if status["state"]=="completed":
        verify_training(attempt,trial,baseline)
        for epoch in EPOCHS:
            record=status["exports"][str(epoch)]
            checked=verify_export(candidate_path(attempt,epoch,record["version"]),attempt/f"checkpoints/epoch_{epoch:03d}",ids,val_hash)
            if record["manifest"]!=checked:
                raise ValueError(f"Completed export differs from its recorded manifest: {folder}")
        return status
    try:
        verify_training(attempt,trial,baseline)
    except (OSError,ValueError,KeyError):
        index=status["attempt"]+1
        attempt=folder/f"attempt_{index:03d}"
        while attempt.exists():
            index+=1
            attempt=folder/f"attempt_{index:03d}"
        status=dict(state="training",attempt=index,started=now(),exports={})
        atomic(path,status)
        worker(args,trial,"train",attempt,folder/f"attempt_{index:03d}_train.log")
        verify_training(attempt,trial,baseline)
    status.update(state="trained",updated=now())
    atomic(path,status)
    for epoch in EPOCHS:
        ck=attempt/f"checkpoints/epoch_{epoch:03d}"
        version=1
        while candidate_path(attempt,epoch,version).parent.exists():
            output=candidate_path(attempt,epoch,version)
            try:
                validated=verify_export(output,ck,ids,val_hash)
            except (OSError,ValueError,KeyError):
                version+=1
            else:
                recorded=status.get("exports",{}).get(str(epoch))
                if recorded and recorded["version"]==version and recorded["manifest"]!=validated:
                    raise ValueError("Previously verified export changed")
                break
        else:
            output=candidate_path(attempt,epoch,version)
            output.parent.mkdir(parents=True,exist_ok=False)
            status.update(state="exporting",epoch=epoch,updated=now())
            atomic(path,status)
            worker(args,trial,"export",output,output.parent/"export.log",ck)
            validated=verify_export(output,ck,ids,val_hash)
        status.setdefault("exports",{})[str(epoch)]=dict(version=version,manifest=validated)
        atomic(path,status)
        print(f"[Export] {trial['model']} {trial['trial']} Epoch {epoch}: 84/84",flush=True)
    status.update(state="completed",ended=now())
    atomic(path,status)
    return status


def execute(args):
    args.root.mkdir(parents=True,exist_ok=True)
    with lock(args.root/"pipeline.lock"):
        with lock(args.root/"worker.lock"):
            pass  # Refuse restart while an orphaned worker still holds the lock.
        estimate=disk_estimate(args.references)
        remaining=sum(estimate["per_trial_bytes"][t["model"]] for t in grid()
                      if state_for(args.root/t["folder"])["state"]!="completed")
        if remaining and shutil.disk_usage(args.root).free<remaining+estimate["fixed_headroom_bytes"]:
            raise ValueError(f"Insufficient disk for remaining trials: need {remaining+estimate['fixed_headroom_bytes']:,} bytes free")
        ids,val_hash=val_contract(args.split)
        fingerprints=data_preflight(args)
        plan=dict(trials=list(grid()),epochs=list(EPOCHS),seed=42,ids=ids,val_hash=val_hash,
                  split_sha256_lf=hashlib.sha256(args.split.read_bytes().replace(b"\r\n",b"\n")).hexdigest(),
                  reference_config_sha256={name:sha(args.references/name/"run_config.json") for name in MODELS.values()},
                  fingerprints=fingerprints,disk_estimate=estimate)
        plan_path=args.root/"search_config.json"
        if plan_path.exists() and read(plan_path)!=plan:
            raise ValueError("This directory contains a different search plan")
        atomic(plan_path,plan)
        approval=dict(plan_sha256=sha(plan_path),code=code_identity())
        if args.action=="preflight":
            smoke=args.root/"preflight"
            smoke.mkdir(exist_ok=True)
            atomic(smoke/"passed.json",dict(state="in_progress",started=now()))
            for trial in (t for t in grid() if t["trial"]=="H09"):
                worker(args,trial,"smoke",smoke,smoke/f"{trial['model']}_{now().replace(':','-')}.log")
            atomic(smoke/"passed.json",dict(at=now(),**approval))
            return
        passed=read(args.root/"preflight/passed.json")
        if any(passed.get(k)!=v for k,v in approval.items()):
            raise ValueError("Preflight is for a different plan")
        atomic(args.root/"execution.json",dict(state="running",started=now(),pid=os.getpid()))
        finished=[]
        for index,trial in enumerate(grid(),1):
            folder=args.root/trial["folder"]
            print(f"[Experiment {index:02d}/27] {trial['model']} {trial['trial']} LR={trial['lr']} Gamma={trial['gamma']}",flush=True)
            try:
                baseline=read(args.references/MODELS[trial["model"]]/"run_config.json")
                status=run_trial(args,trial,baseline,ids,val_hash,state_for(folder))
            except (Exception,KeyboardInterrupt) as exc:
                if folder.is_dir() and state_for(folder)["state"]!="completed":
                    failure=state_for(folder)
                    failure.update(failure_stage=failure["state"],state="failed",error=repr(exc),ended=now())
                    stamp=now().replace(":","-")
                    atomic(folder/f"attempt_{failure['attempt']:03d}_failure_{stamp}.json",failure)
                    atomic(folder/"status.json",failure)
                atomic(args.root/"execution.json",dict(state="failed",trial=trial,ended=now(),error=repr(exc)))
                raise
            finished.append(dict(trial,attempt=status["attempt"],exports=status["exports"]))
            print(f"[Completed] {index:02d}/27",flush=True)
        atomic(args.root/"search_manifest.json",dict(config_sha256=sha(plan_path),trials=finished,candidates=81,maps=6804))
        atomic(args.root/"execution.json",dict(state="completed",ended=now(),pid=os.getpid()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","preflight","run","status"))
    parser.add_argument("--root",type=Path,default=ROOT/"runs/segformer/hyperparameter_tuning")
    parser.add_argument("--references",type=Path,default=ROOT/"runs/segformer")
    parser.add_argument("--split",type=Path,default=ROOT/"SegFormer/data_split.csv")
    parser.add_argument("--npz-dir",type=Path,default=ROOT/"data/multimodal/images")
    parser.add_argument("--masks",type=Path,default=ROOT/"data/data_processed/masks")
    parser.add_argument("--val-masks",type=Path,default=ROOT/"data/data_processed/masks")
    parser.add_argument("--approved",action="store_true")
    args=parser.parse_args()
    if args.action=="plan":
        print(json.dumps(dict(trials=list(grid()),epochs=list(EPOCHS),candidates=81,maps=6804,disk=disk_estimate(args.references)),indent=2))
    elif args.action=="status":
        for t in grid():
            folder=args.root/t["folder"]
            s=state_for(folder)
            train_log=folder/f"attempt_{s['attempt']:03d}"/"epochs.csv"
            epoch=len(rows(train_log)) if train_log.exists() else 0
            print(t["folder"],s["state"],f"epoch={epoch}",f"exports={len(s.get('exports',{}))}",s.get("error",""))
    else:
        if args.action=="run" and not args.approved:
            parser.error("Run requires --approved after GPU preflight review")
        execute(args)


if __name__=="__main__":
    main()
