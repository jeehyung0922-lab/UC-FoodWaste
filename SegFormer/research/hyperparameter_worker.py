"""Execute one isolated Phase 8 training, export or synthetic preflight job."""
import argparse
from pathlib import Path

from early_fusion import (MM_CONTROL, MODALITIES, configure_inputs, load_normalization,
                          mm_identity, read_json)
from train_rgb_loss import CONTROL, digest, initial_identity, split_digest, train
from hyperparameter_search import lock

MODELS = {"rgb": ("SF-RGB-T02", "initial_rgb_loss_v1"),
          "early_fusion": ("SF-MM-M01", "initial_mm_m01_v1"),
          "sssa": ("SF-MM-M02", "initial_mm_m02_v1")}


def setup(args):
    import platform
    import torch
    import transformers

    model=args.model
    base, initial=MODELS[model]
    baseline=read_json(args.references/base/"run_config.json")
    args.initial_state=args.references/initial
    args.device="cuda"
    expected=(baseline["python"],baseline["torch"],baseline["cuda"],baseline["transformers"],baseline["gpu"])
    observed=(platform.python_version(),torch.__version__,torch.version.cuda,transformers.__version__,
              torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    if observed!=expected:
        raise ValueError(f"Reference GPU environment {expected}; observed {observed}")
    if split_digest(args.split)!=baseline["split_sha256_lf"]:
        raise ValueError("Fixed split hash differs from baseline")
    loader=transformers.SegformerForSemanticSegmentation
    if model=="rgb":
        modalities,controls,validator=("rgb",),CONTROL,initial_identity
        prepared=None
        args.normalization_manifest=None
        args.rgb_dir=args.msi_dir=args.thermal_dir=None
        args.rgb_order,args.rgb_scale="rgb",1.0
    else:
        configure_inputs(args)
        modalities,controls=MODALITIES,MM_CONTROL
        args.normalization_manifest=args.references/"mm_m01_train_normalization.json"
        if digest(args.normalization_manifest)!=baseline["normalization_manifest_sha256"]:
            raise ValueError("Train-only normalization hash differs")
        def prepared(sensor,names):
            return load_normalization(args.normalization_manifest,args.split,sensor,names)
        if model=="early_fusion":
            rgb=read_json(args.references/"SF-RGB-T02/run_config.json")
            validator=lambda folder:mm_identity(folder,rgb)
        else:
            from sssa_experiment import CONTROL as SSSA_CONTROL, initial_identity as sssa_identity
            from sssa_model import SSSASegFormer
            controls,loader=SSSA_CONTROL,SSSASegFormer
            m01=read_json(args.references/"SF-MM-M01/run_config.json")
            validator=lambda folder:sssa_identity(folder,m01)
    if baseline["controls"]!=controls or baseline["loss"]!="focal-dice" or baseline["gamma"]!=2:
        raise ValueError("Unexpected reference controls")
    def validate(folder):
        identity=validator(folder)
        if identity!=baseline["initial_state"]:
            raise ValueError("Initialization differs from controlled run")
        return identity
    validate(args.initial_state)
    args.experiment=f"SF-HPO-{model}-{args.trial}"
    args.search_trial=args.trial
    args.search_lr=args.lr
    args.search_checkpoints=(10,20,30)
    args.epochs,args.loss,args.weight_maps=30,"focal-dice",None
    if getattr(args,"multiseed_seed",None) is not None:
        args.experiment=f"SF-MultiSeed-{model}-{args.multiseed_seed}"
        args.epochs=30 if model=="sssa" else 20
        args.search_checkpoints=(args.epochs,)
    args.expected_data_sha256=baseline["data_sha256"]
    for key in ("alpha_fp","beta_fn","smoothing"):
        setattr(args,key,baseline[key])
    return modalities,controls,validate,prepared,loader


def smoke(args, model_class, modalities, prepared):
    import tempfile
    import torch
    from segformer import LABELS, aligned_logits, check_b0
    from dataset import SensorInputs, split_ids
    from losses import segmentation_terms
    from train_rgb_loss import seed_training

    names = split_ids(args.split)["train"]
    if len(names)!=374 or len(split_ids(args.split)["val"])!=84:
        raise ValueError("Unexpected dataset counts")
    if prepared:
        prepared(SensorInputs(args,list(modalities),names),names)
    model,info=model_class.from_pretrained(args.initial_state,local_files_only=True,
                                          use_safetensors=True,output_loading_info=True)
    check_b0(model.config)
    config=model.config
    channels=3 if args.model=="rgb" else 19
    if (any(info.values()) or config.num_channels!=channels or config.label2id!=LABELS
            or config.num_attention_heads!=[1,2,5,8] or config.sr_ratios!=[8,4,2,1]):
        raise ValueError("Incompatible smoke checkpoint")
    with tempfile.TemporaryDirectory() as tmp:
        model.save_pretrained(tmp,safe_serialization=True)
        reloaded,info=model_class.from_pretrained(Path(tmp),local_files_only=True,use_safetensors=True,output_loading_info=True)
        if any(info.values()) or not all(torch.equal(x,reloaded.state_dict()[k]) for k,x in model.state_dict().items()):
            raise ValueError("Smoke checkpoint numerical reload mismatch")
        del reloaded
    model.cuda().train()
    seed_training()
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.search_lr,weight_decay=.01)
    scaler=torch.amp.GradScaler("cuda",enabled=True)
    assert not optimizer.state and optimizer.param_groups[0]["lr"]==args.lr
    torch.cuda.reset_peak_memory_stats()
    x=torch.randn(2,channels,512,768,device="cuda")
    target=torch.zeros(2,512,768,device="cuda",dtype=torch.bool)
    target[:,::2,::2]=True
    with torch.autocast("cuda",dtype=torch.float16):
        logits=aligned_logits(model,x)
    loss=segmentation_terms(logits,target,args.loss,gamma=args.gamma)[0]
    assert logits.shape==(2,2,512,768) and loss.isfinite()
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grads=[p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(g.isfinite().all() for g in grads) and any(torch.count_nonzero(g) for g in grads)
    print(f"Smoke {args.model}: lr={args.lr} gamma={args.gamma} shape={list(logits.shape)} "
          f"loss={float(loss.detach())} peak_allocated_bytes={torch.cuda.max_memory_allocated()}",flush=True)


def run(args):
    if args.action=="export":
        from dataset import split_ids
        ids=sorted(split_ids(args.split)["val"])
        spec=read_json(args.checkpoint/"input_spec.json")
        if {name:digest(args.npz_dir/(name+".npz")) for name in ids}!=spec["validation_npz_sha256"]:
            raise ValueError("Validation NPZ differs from training")
    modalities,controls,validate,prepared,loader=setup(args)
    if args.action=="train":
        train(args,modalities=modalities,controls=controls,state_validator=validate,
              prepared_normalization=prepared,model_class=loader,record_gpu_memory=True)
    elif args.action=="smoke":
        smoke(args,loader,modalities,prepared)
    elif args.model=="sssa":
        from sssa_experiment import export
        args.mode="full"
        export(args)
    else:
        from dataset import split_ids
        from segformer import export
        args.batch_size=2
        if args.model=="rgb":
            args.msi_bands=args.thermal_bands=None
        export(args,split_ids(args.split))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("train","export","smoke"))
    parser.add_argument("--model",choices=MODELS,required=True)
    parser.add_argument("--trial",required=True)
    parser.add_argument("--lr",required=True,type=float)
    parser.add_argument("--gamma",required=True,type=int)
    parser.add_argument("--worker-lock",required=True,type=Path)
    parser.add_argument("--multiseed-seed",type=int,choices=range(43,53),default=argparse.SUPPRESS)
    for k in ("references","split","npz-dir","masks","val-masks","out","checkpoint"):
        parser.add_argument("--"+k,type=Path,required=k!="checkpoint")
    args=parser.parse_args()
    with lock(args.worker_lock):
        run(args)


if __name__=="__main__":
    main()
