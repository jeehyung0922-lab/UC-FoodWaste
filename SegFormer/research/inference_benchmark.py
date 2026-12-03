"""Phase 9: frozen-checkpoint CUDA inference timing and read-only Holdout joins."""
import argparse
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

RESEARCH = Path(__file__).resolve().parent
SEGFORMER = RESEARCH.parent
ROOT = SEGFORMER.parent
sys.path[:0] = [str(RESEARCH), str(SEGFORMER)]

from hyperparameter_search import atomic, lock, now, read, rows, sha
from multiseed_statistics import MODELS, PAIRS, SEEDS, describe, holm, paired, table

FREEZE = "583cfb70761b524fc24eb3be3437e95c36aceafc0fdd3bc507517f0a7e20ef9c"
CHANNELS = dict(rgb=3, early_fusion=19, sssa=19)
GRID = (512, 768)
WARMUP, TIMED, INPUT_SEED = 50, 200, 9009
METRICS = ("region_recall", "small_recall", "tiny_recall", "pixel_recall", "pixel_precision",
           "iou", "auspro", "spro", "pixel_fpr")


def schedule():
    for index, seed in enumerate(SEEDS):
        order = MODELS[index % 3:] + MODELS[:index % 3]
        batches = (1, 2) if index % 2 == 0 else (2, 1)
        for model in order:
            for batch in batches:
                yield dict(model=model, seed=seed, batch=batch)


def checksum(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def immutable(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Existing benchmark contract differs: {path}")
    else:
        atomic(path, value)


def source_inputs(root):
    from multiseed import data_row, verify_freeze
    # The verifier reads frozen records and weights without reopening dataset inputs.
    if (sha(root / "frozen_manifest.json") != FREEZE
            or read(root / "freeze_seal.json")["sha256"] != FREEZE
            or read(root / "execution.json")["state"] != "completed"):
        raise ValueError("Expected completed Phase 8-B and the approved Freeze/Seal SHA-256")
    frozen = read(root / "frozen_manifest.json")
    verify_freeze(root, frozen)
    analysis = root / "statistical_analysis"
    inputs = read(analysis / "report_inputs.json")
    report = rows(analysis / "test_per_seed.csv")
    by_key = {(r["model"], int(r["seed"])): r for r in report}
    expected = {(m, s) for m in MODELS for s in SEEDS}
    if len(report) != 30 or by_key.keys() != expected or inputs["freeze_sha256"] != FREEZE:
        raise ValueError("Holdout report has a mismatched Freeze or model/seed set")
    checkpoints, performance, hashes = {}, {}, []
    for r in frozen["runs"]:
        key = r["model"], r["seed"]
        state = read(root / r["folder"] / "status.json")
        path = root / r["folder"] / "holdout_result.json"
        digest = sha(path)
        hashes.append(digest)
        result = read(path)
        if (state["state"] != "completed" or state["test_result_sha256"] != digest
                or result["freeze_sha256"] != FREEZE or result["threshold"] != r["threshold"]):
            raise ValueError(f"Holdout provenance differs for {key}")
        relative = path.relative_to(root).as_posix()
        original = data_row(*key, result["metrics"], result["regions"], relative)
        if any(by_key[key][k] != ("" if v is None else str(v)) for k, v in original.items()):
            raise ValueError(f"Holdout CSV differs from hashed result for {key}")
        performance[key] = {k: original[k] for k in METRICS}
        checkpoints[key] = {k: r[k] for k in ("model", "seed", "checkpoint", "weights_sha256",
                                              "checkpoint_config_sha256", "input_spec_sha256")}
    if hashes != inputs["splits"]["test"]:
        raise ValueError("Holdout result hashes differ from report inputs")
    return checkpoints, performance, sha(analysis / "test_per_seed.csv")


def model_api():
    modules = {}
    for name, path in (("dataset", SEGFORMER / "dataset.py"), ("segformer", SEGFORMER / "segformer.py"),
                       ("sssa_model", RESEARCH / "sssa_model.py")):
        module = importlib.import_module(name)
        if Path(module.__file__).resolve() != path.resolve():
            raise ImportError(f"{name} resolved to {module.__file__}, expected {path}")
        modules[name] = module
    return modules


def load_model(root, row, modules, device):
    import torch
    from transformers import SegformerForSemanticSegmentation

    s = modules["segformer"]
    cls = modules["sssa_model"].SSSASegFormer if row["model"] == "sssa" else SegformerForSemanticSegmentation
    path = root / row["checkpoint"]
    spec = read(path / "input_spec.json")
    for filename, key in (("model.safetensors", "weights_sha256"), ("config.json", "checkpoint_config_sha256"),
                          ("input_spec.json", "input_spec_sha256")):
        if sha(path / filename) != row[key]:
            raise ValueError(f"Frozen checkpoint file changed: {path / filename}")
    model, info = cls.from_pretrained(path, local_files_only=True, use_safetensors=True, output_loading_info=True)
    s.check_b0(model.config)
    config = model.config
    channels = CHANNELS[row["model"]]
    expected_modalities = ["rgb"] if channels == 3 else ["rgb", "msi", "thermal"]
    projection = model.segformer.encoder.patch_embeddings[0].proj
    if (any(info.values()) or config.num_channels != channels or config.label2id != s.LABELS
            or config.num_attention_heads != [1, 2, 5, 8] or config.sr_ratios != [8, 4, 2, 1]
            or spec["grid_hw"] != list(GRID) or spec["modalities"] != expected_modalities
            or (row["model"] != "sssa" and (not isinstance(projection, torch.nn.Conv2d)
                                             or projection.in_channels != channels))):
        raise ValueError(f"Unexpected model architecture or input contract: {path}")
    model = model.float().to(device).eval()
    params = dict(parameters=sum(p.numel() for p in model.parameters()),
                  trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    if "parameters" in spec and params["parameters"] != spec["parameters"]:
        raise ValueError(f"Frozen parameter count mismatch: {path}")
    return model, params


def smi(arguments):
    try:
        p = subprocess.run(["nvidia-smi", *arguments], capture_output=True, text=True, timeout=10)
        return dict(ok=p.returncode == 0, output=(p.stdout if p.returncode == 0 else p.stderr).strip())
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(ok=False, output=str(exc))


def telemetry():
    return dict(at=now(),
                gpu=smi(["--query-gpu=index,uuid,temperature.gpu,clocks.sm,clocks.mem,power.draw,utilization.gpu",
                         "--format=csv,noheader,nounits"]),
                processes=smi(["--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
                               "--format=csv,noheader,nounits"]))


def gpu_context(modules):
    import torch
    import scipy
    import transformers

    if not torch.cuda.is_available() or "RTX 5090" not in torch.cuda.get_device_name(0):
        raise ValueError("Phase 9 requires an RTX 5090 CUDA device")
    if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
        raise ValueError("Environment requests overriding TF32 matmul precision")
    # Pick one PyTorch precision API generation. Do not modify device settings.
    if hasattr(torch.backends, "fp32_precision") and hasattr(torch.backends.cudnn, "conv"):
        switches = [(torch.backends, "fp32_precision"), (torch.backends.cuda.matmul, "fp32_precision"),
                    (torch.backends.cudnn, "fp32_precision"), (torch.backends.cudnn.conv, "fp32_precision")]
        for backend, attribute in switches:
            setattr(backend, attribute, "ieee")
        precision = dict(api="fp32_precision", global_fp32=torch.backends.fp32_precision,
                         matmul=torch.backends.cuda.matmul.fp32_precision, cudnn=torch.backends.cudnn.fp32_precision,
                         cudnn_conv=torch.backends.cudnn.conv.fp32_precision)
    else:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        precision = dict(api="allow_tf32", matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
                         cudnn_tf32=torch.backends.cudnn.allow_tf32)
    props = torch.cuda.get_device_properties(0)
    uuid = getattr(props, "uuid", None)
    if uuid is None:
        raise RuntimeError("Cannot establish stable CUDA device UUID for resume")
    identity = dict(gpu=props.name, uuid=str(uuid), capability=list(torch.cuda.get_device_capability(0)),
                    torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    transformers=transformers.__version__, python=platform.python_version(), executable=sys.executable,
                    scipy=scipy.__version__, numpy=np.__version__, platform=platform.platform(),
                    precision=precision, cudnn_enabled=torch.backends.cudnn.enabled,
                    cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
                    deterministic=torch.are_deterministic_algorithms_enabled(),
                    matmul_precision=torch.get_float32_matmul_precision(),
                    environment={k:os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES","NVIDIA_TF32_OVERRIDE",
                        "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE","CUBLAS_WORKSPACE_CONFIG","CUDA_LAUNCH_BLOCKING")},
                    modules={k:v.__file__ for k,v in modules.items()},
                    driver_inventory=smi(["--query-gpu=uuid,driver_version", "--format=csv,noheader,nounits"]))
    return torch.device("cuda", 0),identity


def synthetic(device):
    import torch
    cpu = torch.randn(2, 19, *GRID, dtype=torch.float32, generator=torch.Generator().manual_seed(INPUT_SEED))
    return {(b,c):cpu[:b,:c].contiguous().to(device) for b in (1,2) for c in (3,19)}, hashlib.sha256(cpu.numpy().tobytes()).hexdigest()


def timing(model, x, align, timed=True):
    import torch

    device = x.device
    before = telemetry() if timed else None
    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        output = align(model, x)
        if output.shape != (len(x), 2, *GRID) or output.dtype != torch.float32 or not torch.isfinite(output).all().item():
            raise ValueError("Expected finite aligned FP32 logits")
        del output
        if not timed:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            align(model,x)
            end.record()
            end.synchronize()
            if start.elapsed_time(end) <= 0:
                raise ValueError("CUDA Events did not return a positive time")
            return
        events = [(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(TIMED)]
        # Event handles are initialized lazily on their first record.
        for start,end in events:
            start.record()
            end.record()
        torch.cuda.synchronize(device)
        for _ in range(WARMUP):
            align(model,x)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        for start,end in events:
            start.record()
            align(model,x)
            end.record()
        torch.cuda.synchronize(device)
        result = dict(latency=[start.elapsed_time(end) for start,end in events],
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return dict(result, before=before, after=telemetry())


def reusable(path, stamp):
    record = read(path)
    payload = record["payload"]
    samples = payload["latency"]
    if (record["stamp"] != stamp or record["sha256"] != checksum(payload) or len(samples) != TIMED
            or any(not math.isfinite(t) or t <= 0 for t in samples)):
        raise ValueError(f"Measurement contract or payload invalid: {path}")
    return payload


def measure(case, payload):
    values=np.asarray(payload["latency"])
    mean=float(values.mean())
    return dict(**case, mean_batch_ms=mean, median_batch_ms=float(np.median(values)),
                sd_batch_ms=float(values.std(ddof=1)), p95_batch_ms=float(np.percentile(values,95)),
                ms_per_image=mean/case["batch"], images_per_second=1000*case["batch"]/mean,
                **{k:payload[k] for k in ("parameters","trainable_parameters","peak_allocated_bytes","peak_reserved_bytes")})


def analysis(records):
    table_by_key={(r["model"],r["seed"],r["batch"]):r for r in records}
    if len(records)!=60 or set(table_by_key)!={(c["model"],c["seed"],c["batch"]) for c in schedule()}:
        raise ValueError("All 60 unique checkpoint/batch results are required")
    summary,tests=[],[]
    for batch in (1,2):
        for model in MODELS:
            for metric in ("mean_batch_ms","ms_per_image","images_per_second","peak_allocated_bytes","peak_reserved_bytes"):
                summary.append(dict(model=model,batch=batch,metric=metric,
                                    **describe([table_by_key[model,s,batch][metric] for s in SEEDS])))
        family=[]
        for left,right in PAIRS:
            metric="mean_batch_ms"
            a,b=([table_by_key[m,s,batch][metric] for s in SEEDS] for m in (left,right))
            r,d=paired(a,b)
            family.append(dict(batch=batch,pair=f"{left} - {right}",mean_difference_ms=r["mean"],
                sd_ms=r["sd"],ci_low_ms=r["ci_low"],ci_high_ms=r["ci_high"],n=10,df=9,
                t=r["t"],p_raw=r["p_raw"],dz=r["dz"],seed_differences_ms=json.dumps(dict(zip(SEEDS,d)))))
        for r,p in zip(family,holm([r["p_raw"] for r in family])):
            tests.append(dict(r,p_holm=p,significant=None if p is None else p<.05))
    return summary,tests


def publish(out, cases, payloads, performance, stamp):
    from inference_benchmark_report import report

    records=[measure(c,p) for c,p in zip(cases,payloads,strict=True)]
    summary,tests=analysis(records)
    complexity=[]
    for model in MODELS:
        counts={(r["parameters"],r["trainable_parameters"]) for r in records if r["model"]==model}
        if len(counts)!=1:
            raise ValueError(f"Inconsistent parameter count for {model}")
        total,trainable=counts.pop()
        complexity.append(dict(model=model,parameters=total,trainable_parameters=trainable,gflops="N/A",macs="N/A",
                               operation_coverage="not verified; complete operation count unavailable"))
    fingerprint=checksum(dict(stamp=stamp,units=[checksum(p) for p in payloads]))
    seal=out/"report_manifest.json"
    if seal.exists():
        manifest=read(seal)
        if manifest["identity"]!=fingerprint or any(sha(out/k)!=v for k,v in manifest["files"].items()):
            raise ValueError("Published benchmark report changed")
        return
    with TemporaryDirectory(dir=out) as tmp:
        directory=Path(tmp)
        table(directory/"benchmark_per_seed.csv",records)
        table(directory/"latency_samples.csv",[dict(**c,iteration=i,batch_ms=t)
              for c,p in zip(cases,payloads,strict=True) for i,t in enumerate(p["latency"],1)])
        table(directory/"benchmark_summary.csv",summary)
        table(directory/"paired_t_tests.csv",tests)
        table(directory/"model_complexity.csv",complexity)
        integrated=[dict(r,**performance[r["model"],r["seed"]]) for r in records]
        table(directory/"performance_vs_cost.csv",integrated)
        report(directory,records,summary,tests,integrated)
        files={p.relative_to(directory).as_posix():sha(p) for p in directory.rglob("*") if p.is_file()}
        for name in files:
            destination=out/name
            destination.parent.mkdir(exist_ok=True,parents=True)
            if destination.exists() and sha(destination)!=files[name]:
                raise ValueError(f"Previous incomplete report differs: {destination}")
            if not destination.exists():
                (directory/name).rename(destination)
        atomic(seal,dict(identity=fingerprint,files=files))


def run(args):
    import torch
    root,out=args.multiseed.resolve(),args.out.resolve()
    if root==out or root in out.parents or out in root.parents:
        raise ValueError("Benchmark output must be separate from Phase 8-B")
    out.mkdir(parents=True,exist_ok=True)
    with lock(out/"pipeline.lock"):
        checkpoints,performance,performance_sha=source_inputs(root)
        modules=model_api()
        device,environment=gpu_context(modules)
        x,input_sha=synthetic(device)
        cases=list(schedule())
        config=dict(freeze_sha256=FREEZE, schedule=cases, warmup=WARMUP, iterations=TIMED, dtype="float32",
                    grid=list(GRID), input_seed=INPUT_SEED, input_sha256=input_sha, holdout_csv_sha256=performance_sha,
                    sources={n:sha(RESEARCH/n) for n in ("inference_benchmark.py","inference_benchmark_report.py")})
        immutable(out/"benchmark_config.json",config)
        immutable(out/"environment.json",environment)
        immutable(out/"checkpoint_manifest.json",dict(freeze_sha256=FREEZE,runs=list(checkpoints.values())))
        stamp=checksum([config,environment,list(checkpoints.values())])
        if args.action=="preflight":
            counts={}
            for key,record in checkpoints.items():
                model,params=load_model(root,record,modules,device)
                if counts.setdefault(key[0],params)!=params:
                    raise ValueError(f"Inconsistent model parameters: {key}")
                for batch in (1,2):
                    timing(model,x[batch,CHANNELS[key[0]]],modules["segformer"].aligned_logits,timed=False)
                del model
                torch.cuda.empty_cache()
            immutable(out/"preflight.json",dict(stamp=stamp,models=counts,cases=60))
            print("Preflight passed: 30 verified checkpoints and 60 CUDA sanity cases")
            return
        if read(out/"preflight.json")["stamp"]!=stamp:
            raise ValueError("Matching successful server Preflight required")
        results=out/"measurements"
        results.mkdir(exist_ok=True)
        payloads=[]
        for index,c in enumerate(cases,1):
            key=c["model"],c["seed"]
            case_stamp=checksum([stamp,c])
            path=results/f"{key[0]}_{key[1]}_b{c['batch']}.json"
            atomic(out/"execution.json",dict(state="running",done=index-1,total=60,current=c,pid=os.getpid(),at=now()))
            try:
                if not path.exists():
                    model,params=load_model(root,checkpoints[key],modules,device)
                    if params!=read(out/"preflight.json")["models"][key[0]]:
                        raise ValueError(f"Preflight parameter count changed: {key}")
                    payload=dict(**timing(model,x[c["batch"],CHANNELS[key[0]]],modules["segformer"].aligned_logits),**params)
                    del model
                    torch.cuda.empty_cache()
                    atomic(path,dict(stamp=case_stamp,sha256=checksum(payload),payload=payload))
                payloads.append(reusable(path,case_stamp))
                print(f"{index:02d}/60 {key[0]} seed {key[1]} batch {c['batch']}",flush=True)
            except (Exception, KeyboardInterrupt) as exc:
                failure=dict(state="failed",current=c,done=index-1,total=60,error=repr(exc),at=now())
                atomic(out/f"failure_{failure['at'].replace(':','-')}.json",failure)
                atomic(out/"execution.json",failure)
                raise
        try:
            publish(out,cases,payloads,performance,stamp)
        except (Exception, KeyboardInterrupt) as exc:
            failure=dict(state="failed",stage="report",done=60,total=60,error=repr(exc),at=now())
            atomic(out/f"failure_{failure['at'].replace(':','-')}.json",failure)
            atomic(out/"execution.json",failure)
            raise
        atomic(out/"execution.json",dict(state="completed",done=60,total=60,at=now()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","preflight","run","status"))
    parser.add_argument("--multiseed",type=Path,default=ROOT/"runs/segformer/multiseed")
    parser.add_argument("--out",type=Path,default=ROOT/"runs/segformer/inference_benchmark")
    args=parser.parse_args()
    if args.action=="plan":
        print(json.dumps(dict(freeze_sha256=FREEZE,warmup=WARMUP,timed=TIMED,schedule=list(schedule())),indent=2))
    elif args.action=="status":
        path=args.out/"execution.json"
        print(json.dumps(read(path) if path.exists() else dict(state="pending",preflight=(args.out/"preflight.json").exists()),indent=2))
    else:
        run(args)
