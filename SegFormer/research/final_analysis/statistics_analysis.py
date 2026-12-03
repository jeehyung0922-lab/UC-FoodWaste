"""Independent Phase 10 analysis of the verified CSV and raw CUDA measurements."""
import csv
from itertools import product
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
SEG = ROOT / "runs" / "segformer"
OUT = SEG / "final_research_reproduction"
BACKUP = SEG / "backup_20261203_135625" / "verified"
MS = BACKUP / "multiseed"
ST = MS / "statistical_analysis"
BENCH = BACKUP / "inference_benchmark"
MODELS = ("rgb", "early_fusion", "sssa")
NAMES = {"rgb":"RGB", "early_fusion":"Early Fusion", "sssa":"S-SSA"}
SEEDS = tuple(range(43, 53))
PAIRS = (("early_fusion","rgb"), ("sssa","rgb"), ("early_fusion","sssa"))
PRIMARY = "small_recall"
SECONDARY = ("region_recall","tiny_recall","pixel_recall","pixel_precision","iou","auspro","spro","pixel_fpr")
COUNTS = ("detected_regions","missed_regions","tp","fp","fn","tn")
SIGN = np.array(tuple(product((-1,1), repeat=10)))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def save(name, records):
    keys = list(dict.fromkeys(k for row in records for k in row))
    path = OUT / "tables" / (name + ".csv")
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f,fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)


def describe(values):
    a=np.asarray(values,dtype=float)
    assert len(a)==10 and np.isfinite(a).all()
    sd=float(a.std(ddof=1)) if np.ptp(a) else 0.
    mean=float(a.mean())
    half=float(stats.t.ppf(.975,9))*sd/np.sqrt(10)
    return dict(n=10,mean=mean,sd=sd,median=float(np.median(a)),minimum=float(a.min()),maximum=float(a.max()),
                ci_low=mean-half,ci_high=mean+half)


def paired(a,b):
    d=np.asarray(a)-np.asarray(b)
    desc=describe(d)
    sd=desc["sd"]
    t,p=stats.ttest_rel(a,b) if sd else (None,None)
    sh=stats.shapiro(d) if sd else None
    null=np.abs(SIGN@d/10)
    eps=1e-15*max(1.,float(np.abs(d).max()))
    return dict(**desc,t=float(t) if sd else None,p_raw=float(p) if sd else None,
                dz=desc["mean"]/sd if sd else None,shapiro_w=float(sh.statistic) if sh else None,
                shapiro_p=float(sh.pvalue) if sh else None,sign_flip_p=float(np.mean(null>=abs(desc["mean"])-eps)))


def holm(group,key):
    finite=sorted((r["p_raw"],i) for i,r in enumerate(group) if r["p_raw"] is not None)
    for r in group:
        r[key]=None
    running=0.
    for rank,(p,i) in enumerate(finite):
        running=max(running,min(1.,(len(group)-rank)*p))
        group[i][key]=running


def equal(observed, prior, names, atol=2e-12):
    for a,b in names.items():
        x,y=observed[a],prior[b]
        if x is None and y in (None,""):
            continue
        assert math.isclose(x,float(y),rel_tol=2e-12,abs_tol=atol),(a,x,y)


def clinical():
    freeze=read(MS/"frozen_manifest.json")
    seal=sha(MS/"frozen_manifest.json")
    assert seal==read(MS/"freeze_seal.json")["sha256"]
    frozen={(r["model"],r["seed"]):r for r in freeze["runs"]}
    assert set(frozen)==set(product(MODELS,SEEDS))
    persisted=rows(ST/"paired_t_tests.csv")
    thresholds={(r["model"],int(r["seed"])):float(r["threshold"]) for r in rows(ST/"thresholds.csv")}
    inputs=read(ST/"report_inputs.json")
    assert inputs["freeze_sha256"]==seal
    split_data={}
    descriptive,tests,diffs=[],[],[]
    summaries={}
    for split,den in (("validation",(242,42,12)),("test",(260,52,21))):
        data=rows(ST/f"{split}_per_seed.csv")
        lookup={(r["model"],int(r["seed"])):r for r in data}
        assert len(data)==len(lookup)==30 and set(lookup)==set(frozen)
        hashes=[]
        for key,r in lookup.items():
            assert tuple(int(r[k]) for k in ("regions","small_regions","tiny_regions"))==den
            for k in (*COUNTS,PRIMARY,*SECONDARY,"small_detected","tiny_detected"):
                r[k]=float(r[k])
            tp,fp,fn,tn=(r[k] for k in ("tp","fp","fn","tn"))
            assert tp+fp+fn+tn==84*512*768
            expected=dict(pixel_recall=tp/(tp+fn),pixel_precision=tp/(tp+fp),iou=tp/(tp+fp+fn),
                          pixel_fpr=fp/(fp+tn),region_recall=r["detected_regions"]/den[0],
                          small_recall=r["small_detected"]/den[1],tiny_recall=r["tiny_detected"]/den[2])
            equal(r,expected,{k:k for k in expected})
            assert r["detected_regions"]+r["missed_regions"]==den[0]
            path=MS/r["result_path"]
            path=path/"evaluation_summary.json" if split=="validation" else path
            hashes.append(sha(path))
            result=read(path)
            t=result["selected_threshold"] if split=="validation" else result["threshold"]
            assert t==thresholds[key]==frozen[key]["threshold"]
            source=result if split=="validation" else result["metrics"]
            equal(r,source,{k:k for k in (*COUNTS,*SECONDARY) if k!="tiny_recall"})
            if split=="test":
                assert result["freeze_sha256"]==seal and read(path.with_name("status.json"))["test_result_sha256"]==sha(path)
        assert hashes==inputs["splits"][split]
        split_data[split]=lookup
        summary=[]
        for metric in (PRIMARY,*SECONDARY,*COUNTS,"small_detected","tiny_detected"):
            vals={m:[lookup[m,s][metric] for s in SEEDS] for m in MODELS}
            for m in MODELS:
                d=describe(vals[m])
                descriptive.append(dict(split=split,metric=metric,model=m,**d))
                summary.append(dict(metric=metric,model=m,**d,delta_vs_rgb=d["mean"]-np.mean(vals["rgb"])))
            if metric not in (PRIMARY,*SECONDARY):
                continue
            family=[]
            for a,b in PAIRS:
                for s,x,y in zip(SEEDS,vals[a],vals[b]):
                    diffs.append(dict(split=split,metric=metric,left=a,right=b,seed=s,difference=x-y))
                family.append(dict(split=split,metric=metric,left=a,right=b,**paired(vals[a],vals[b])))
            holm(family,"p_holm_metric")
            tests.extend(family)
        holm([r for r in tests if r["split"]==split and r["metric"] in SECONDARY],"p_holm_secondary24")
        for r in (v for v in tests if v["split"]==split and v["metric"]==PRIMARY):
            r["p_holm_secondary24"]=None
            prior=next(v for v in persisted if v["split"]==split and v["pair"]==f"{r['left']} - {r['right']}")
            equal(r,prior,{"mean":"mean","sd":"sd","ci_low":"ci_low","ci_high":"ci_high","t":"t","p_raw":"p_raw",
                         "p_holm_metric":"p_holm","dz":"dz","shapiro_w":"shapiro_w","shapiro_p":"shapiro_p","sign_flip_p":"permutation_p"})
        save(f"final_{split}_performance",summary)
        summaries[split]=summary
    save("seed_descriptive",descriptive)
    save("all_metric_pairwise",tests)
    save("paired_differences",diffs)
    save("effect_sizes_and_ci",[{k:r[k] for k in ("split","metric","left","right","mean","sd","ci_low","ci_high","dz")} for r in tests])
    return split_data,summaries,tests,diffs,thresholds,freeze


def compute_cost(split_data):
    previous={(r["model"],int(r["seed"]),int(r["batch"])):r for r in rows(BENCH/"benchmark_per_seed.csv")}
    timing={}
    for r in rows(BENCH/"latency_samples.csv"):
        key=r["model"],int(r["seed"]),int(r["batch"])
        sample=timing.setdefault(key,{})
        i=int(r["iteration"])
        assert i not in sample
        sample[i]=float(r["batch_ms"])
    assert set(timing)==set(previous)==set(product(MODELS,SEEDS,(1,2)))
    data=[]
    for (m,s,b),sample in timing.items():
        assert set(sample)==set(range(1,201))
        a=np.array(list(sample.values()))
        assert np.isfinite(a).all() and (a>0).all()
        record=previous[m,s,b]
        raw=read(BENCH/"measurements"/f"{m}_{s}_b{b}.json")
        payload=raw["payload"]
        canonical=json.dumps(payload,sort_keys=True,allow_nan=False,separators=(",",":")).encode()
        assert hashlib.sha256(canonical).hexdigest()==raw["sha256"]
        assert np.array_equal(a,payload["latency"])
        c=dict(model=m,seed=s,batch=b,mean_batch_ms=a.mean(),median_batch_ms=np.median(a),
               sd_batch_ms=a.std(ddof=1),p95_batch_ms=np.percentile(a,95),ms_per_image=a.mean()/b,
               images_per_second=1000*b/a.mean())
        for k in ("parameters","trainable_parameters","peak_allocated_bytes","peak_reserved_bytes"):
            c[k]=int(payload[k])
        equal(c,record,{k:k for k in c if k!="model"})
        data.append(c)
    prior=rows(BENCH/"paired_t_tests.csv")
    prior_summary=rows(BENCH/"benchmark_summary.csv")
    index={(r["model"],r["seed"],r["batch"]):r for r in data}
    tests,summary=[],[]
    for b in (1,2):
        family=[]
        for m in MODELS:
            for metric in ("mean_batch_ms","median_batch_ms","p95_batch_ms","ms_per_image","images_per_second",
                           "peak_allocated_bytes","peak_reserved_bytes","parameters","trainable_parameters"):
                v=dict(model=m,batch=b,metric=metric,**describe([index[m,s,b][metric] for s in SEEDS]))
                prior_row=next((r for r in prior_summary if r["model"]==m and int(r["batch"])==b and r["metric"]==metric),None)
                if prior_row:
                    equal(v,prior_row,{k:k for k in ("mean","sd","ci_low","ci_high")})
                summary.append(v)
        for a,c in PAIRS:
            family.append(dict(batch=b,left=a,right=c,**paired([index[a,s,b]["mean_batch_ms"] for s in SEEDS],
                                                               [index[c,s,b]["mean_batch_ms"] for s in SEEDS])))
        holm(family,"p_holm")
        for r in family:
            v=next(x for x in prior if int(x["batch"])==b and x["pair"]==f"{r['left']} - {r['right']}")
            equal(r,v,{"mean":"mean_difference_ms","sd":"sd_ms","ci_low":"ci_low_ms","ci_high":"ci_high_ms",
                       "t":"t","p_raw":"p_raw","p_holm":"p_holm","dz":"dz"})
        tests.extend(family)
    frozen=read(MS/"frozen_manifest.json")
    train={}
    for r in frozen["runs"]:
        log=rows(MS/r["epochs_csv"])
        assert len(log)==r["epochs"]
        train[r["model"],r["seed"]]=dict(train_seconds=sum(float(v["train_seconds"]) for v in log),
            train_peak_bytes=max(int(v["train_peak_allocated_bytes"]) for v in log))
    for m in MODELS:
        for key in ("train_seconds","train_peak_bytes"):
            summary.append(dict(model=m,batch="",metric=key,**describe([train[m,s][key] for s in SEEDS])))
    save("cost_per_seed",data)
    save("compute_cost",summary)
    save("latency_pairwise",tests)
    save("final_performance_cost",[dict(r,**train[r["model"],r["seed"]],
        **{k:split_data["test"][r["model"],r["seed"]][k] for k in (PRIMARY,*SECONDARY)},gflops="N/A",macs="N/A") for r in data])
    return data,summary,tests,train
