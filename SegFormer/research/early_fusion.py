"""Prepare and run SF-MM-M01 using the SF-RGB-T02 training path."""
import argparse
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from build_train_weight_maps import SEGFORMER, digest, split_digest
from dataset import GRID, RGB_MEAN, RGB_STD, SensorInputs, split_ids
from losses import segmentation_terms
from train_rgb_loss import CONTROL, initial_identity, seed_training, train, write_json

MODALITIES = ("rgb", "msi", "thermal")
MSI = ",".join(map(str, range(3,18)))
THERMAL = "18"
PROJECTION = "segformer.encoder.patch_embeddings.0.proj.weight"
MM_CONTROL = dict(CONTROL, modalities=list(MODALITIES), input_channels=19, fusion="early_channel_concat")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def t02_config(path):
    config = read_json(path)
    if (config["experiment"] != "SF-RGB-T02" or config["controls"] != CONTROL or config["epochs"] != 20
            or config["loss"] != "focal-dice" or config["gamma"] != 2 or config["optimizer_initial_state"] != "empty"
            or (config["alpha_fp"], config["beta_fn"], config["smoothing"]) != (.3,.7,.5)):
        raise ValueError("Expected recorded SF-RGB-T02 controls")
    return config


def expand_state(state):
    weight = state[PROJECTION]
    if weight.ndim != 4 or tuple(weight.shape) != (32,3,7,7):
        raise ValueError("Expected MiT-B0 RGB first projection [32,3,7,7]")
    return dict(state) | {PROJECTION: torch.cat((weight, weight.new_zeros((32,16,7,7))), dim=1)}


def check_transfer(rgb, multimodal):
    expected = expand_state(rgb)
    if expected.keys() != multimodal.keys():
        raise ValueError("Expanded model state keys differ")
    for name, value in expected.items():
        if value.dtype != multimodal[name].dtype or not torch.equal(value, multimodal[name]):
            raise ValueError(f"Expanded model tensor differs: {name}")


def expand(args):
    from segformer import LABELS, check_b0
    from transformers import SegformerForSemanticSegmentation

    baseline = t02_config(args.t02_config)
    identity = initial_identity(args.rgb_initial)
    if identity["files"] != baseline["initial_state"]["files"]:
        raise ValueError("RGB initial state differs from the state recorded by T02")
    rgb, details = SegformerForSemanticSegmentation.from_pretrained(
        args.rgb_initial, local_files_only=True, use_safetensors=True, output_loading_info=True)
    check_b0(rgb.config)
    if (any(details.values()) or rgb.config.num_channels != 3 or
            rgb.config.label2id != LABELS):
        raise ValueError(f"Invalid RGB initial state: {details}")
    config = deepcopy(rgb.config)
    config.num_channels = 19
    config._name_or_path = "shared-early-fusion-initial-state"
    model = SegformerForSemanticSegmentation(config)
    model.load_state_dict(expand_state(rgb.state_dict()), strict=True)
    check_transfer(rgb.state_dict(), model.state_dict())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp) / "initial"
        model.save_pretrained(stage, safe_serialization=True)
        reloaded, details = SegformerForSemanticSegmentation.from_pretrained(
            stage, local_files_only=True, use_safetensors=True, output_loading_info=True)
        if any(details.values()) or reloaded.config.num_channels != 19:
            raise ValueError(f"Expanded checkpoint failed strict reload: {details}")
        check_transfer(rgb.state_dict(), reloaded.state_dict())
        write_json(stage / "initial_state.json", dict(
            controls=MM_CONTROL, rgb_initial_state=identity, t02_config_sha256=digest(args.t02_config),
            files={name:digest(stage/name) for name in ("config.json","model.safetensors")},
            policy="Preserve all parameters and buffers; append 16 zero channels to first projection only.",
            projection=PROJECTION, source_bands={"rgb":[2,1,0],"msi":list(range(3,18)),"thermal":[18]}))
        stage.rename(args.out)


def mm_identity(folder, baseline):
    meta = read_json(folder / "initial_state.json")
    if (meta["controls"] != MM_CONTROL or meta["rgb_initial_state"]["files"] != baseline["initial_state"]["files"]
            or set(meta["files"]) != {"config.json","model.safetensors"}):
        raise ValueError("19-channel state does not correspond to T02")
    for name, value in meta["files"].items():
        if digest(folder / name) != value:
            raise ValueError(f"Expanded state hash mismatch: {name}")
    return meta


def configure_inputs(args):
    args.rgb_dir = args.msi_dir = args.thermal_dir = None
    args.rgb_order, args.rgb_scale = "rgb", 1.0
    args.msi_bands, args.thermal_bands = MSI, THERMAL


def normalization_stats(args, fit=None):
    if fit is None:
        from segformer import fit_normalization as fit
    configure_inputs(args)
    train_names = split_ids(args.split)["train"]
    if len(train_names) != 374:
        raise ValueError("Expected 374 Train inputs for normalization")
    sensor = SensorInputs(args, list(MODALITIES), train_names)
    normalization = fit(sensor, train_names)
    validate_normalization(normalization)
    manifest = dict(split_sha256_lf=split_digest(args.split), train_ids=train_names,
                    sources=sensor.source_info(), normalization=normalization,
                    train_npz_sha256={name:digest(sensor.packed_files[name]) for name in train_names},
                    method="Original Train-only per-channel population mean/std; std < 1e-6 becomes 1")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, manifest)


def validate_normalization(norm):
    if set(norm) != set(MODALITIES) or norm["rgb"] != {"mean":RGB_MEAN,"std":RGB_STD}:
        raise ValueError("Normalization differs from the fixed RGB contract")
    for modality,size in zip(MODALITIES,(3,15,1)):
        mean = np.asarray(norm[modality]["mean"])
        std = np.asarray(norm[modality]["std"])
        if mean.shape != (size,) or std.shape != (size,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any():
            raise ValueError(f"Invalid {modality} normalization")


def load_normalization(path, split, sensor, names):
    meta = read_json(path)
    if (meta["split_sha256_lf"] != split_digest(split) or meta["train_ids"] != names
            or meta["sources"] != sensor.source_info() or set(meta["train_npz_sha256"]) != set(names)):
        raise ValueError("Prepared normalization does not match the fixed Train split or band order")
    for name in names:
        if digest(sensor.packed_files[name]) != meta["train_npz_sha256"][name]:
            raise ValueError(f"Normalization input has changed: {name}")
    validate_normalization(meta["normalization"])
    return meta["normalization"]


def run_training(args):
    import transformers

    baseline = t02_config(args.t02_config)
    if (torch.__version__ != baseline["torch"] or torch.version.cuda != baseline["cuda"]
            or transformers.__version__ != baseline["transformers"]):
        raise ValueError("Use the same existing Torch/CUDA/Transformers environment as T02")
    configure_inputs(args)
    args.experiment, args.loss = "SF-MM-M01", "focal-dice"
    args.epochs, args.gamma, args.alpha_fp, args.beta_fn, args.smoothing = 20, 2, .3, .7, .5
    args.weight_maps = None
    args.expected_data_sha256 = baseline["data_sha256"]
    train(args, modalities=MODALITIES, controls=MM_CONTROL,
          state_validator=lambda folder:mm_identity(folder,baseline),
          prepared_normalization=lambda sensor,names:load_normalization(
              args.normalization_manifest,args.split,sensor,names))


def precision_switches():
    """Select one PyTorch precision API generation."""
    if hasattr(torch.backends, "fp32_precision"):
        return [
            ("global", torch.backends, "fp32_precision", "ieee"),
            ("cuda_matmul", torch.backends.cuda.matmul, "fp32_precision", "ieee"),
            ("cudnn", torch.backends.cudnn, "fp32_precision", "ieee"),
            ("cudnn_conv", torch.backends.cudnn.conv, "fp32_precision", "ieee"),
        ]
    return [
        ("cuda_matmul_allow_tf32", torch.backends.cuda.matmul, "allow_tf32", False),
        ("cudnn_allow_tf32", torch.backends.cudnn, "allow_tf32", False),
    ]


@contextmanager
def ieee_cuda():
    switches = precision_switches()
    original = [getattr(backend, attr) for _, backend, attr, _ in switches]
    try:
        for _, backend, attr, value in switches:
            setattr(backend, attr, value)
        yield
    finally:
        for (_, backend, attr, _), value in zip(switches, original):
            setattr(backend, attr, value)


def fp32_outputs(rgb, multi, x):
    projection = PROJECTION.removesuffix(".weight")
    with torch.inference_mode(), torch.autocast(x.device.type, enabled=False):
        results = []
        for model, inputs in ((rgb, x[:, :3]), (multi, x)):
            if model.training or inputs.dtype != torch.float32:
                raise ValueError("Smoke comparison requires eval mode and FP32 inputs")
            first = model.get_submodule(projection)(inputs)
            logits = model(inputs).logits
            if first.dtype != torch.float32 or logits.dtype != torch.float32:
                raise ValueError("Smoke comparison produced non-FP32 outputs")
            results.append((first.cpu(), logits.cpu()))
    return results


def difference(reference, observed):
    if reference.shape != observed.shape or not reference.isfinite().all() or not observed.isfinite().all():
        raise ValueError("Incompatible or non-finite comparison outputs")
    delta = (reference-observed).abs()
    failed = delta > 2e-5 + 1e-4 * reference.abs()
    return dict(shape=list(reference.shape), mismatched=int(failed.sum()), elements=reference.numel(),
                max_absolute=float(delta.max()), mean_absolute=float(delta.mean()))


def smoke(args):
    from segformer import aligned_logits, select_device
    from transformers import SegformerForSemanticSegmentation as Model

    baseline = t02_config(args.t02_config)
    if initial_identity(args.rgb_initial)["files"] != baseline["initial_state"]["files"]:
        raise ValueError("RGB initial state differs from T02")
    mm_identity(args.initial_state, baseline)
    rgb, rgb_details = Model.from_pretrained(args.rgb_initial, local_files_only=True, use_safetensors=True,
                                             output_loading_info=True)
    multi, mm_details = Model.from_pretrained(args.initial_state, local_files_only=True, use_safetensors=True,
                                              output_loading_info=True)
    if any(rgb_details.values()) or any(mm_details.values()):
        raise ValueError(f"Smoke checkpoint load mismatch: RGB={rgb_details}, 19ch={mm_details}")
    rgb.eval()
    multi.eval()
    check_transfer(rgb.state_dict(), multi.state_dict())
    seed_training()
    device = select_device(args.device)
    cuda = device.type == "cuda"
    rgb.to(device=device,dtype=torch.float32)
    multi.to(device=device,dtype=torch.float32)
    height, width = GRID if cuda else (64, 96)
    x = torch.randn(2 if cuda else 1, 19, height, width,device=device,dtype=torch.float32)
    default = fp32_outputs(rgb,multi,x)
    def report(a,b):
        return dict(projection=difference(a[0],b[0]), logits=difference(a[1],b[1]))
    diagnostic = dict(exact_checkpoint_tensors=True, torch_version=torch.__version__,
                      device=str(device), eval_mode=True, dtype="float32", autocast=False,
                      device_default=report(*default))
    gate = default
    if cuda:
        diagnostic["cuda_default_precision"] = {name:getattr(backend, attr)
                                                 for name,backend,attr,_ in precision_switches()}
        diagnostic["precision_env"] = {name:os.environ.get(name) for name in
                                        ("NVIDIA_TF32_OVERRIDE","TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")}
    if args.diagnose_fp32:
        if not cuda:
            raise ValueError("--diagnose-fp32 requires CUDA to compare with CPU")
        if os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
            raise ValueError("Clear TORCH_ALLOW_TF32_CUBLAS_OVERRIDE for an IEEE comparison")
        with ieee_cuda():
            gate = fp32_outputs(rgb,multi,x)
        diagnostic["cuda_ieee"] = report(*gate)
        rgb.cpu()
        multi.cpu()
        torch.set_num_threads(min(os.cpu_count() or 1, 8))
        cpu = fp32_outputs(rgb,multi,x.cpu())
        diagnostic["cpu_fp32"] = report(*cpu)
        diagnostic["cpu_vs_cuda_ieee_rgb"] = report(cpu[0],gate[0])
        diagnostic["cpu_vs_cuda_ieee_19ch"] = report(cpu[1],gate[1])
        multi.to(device)
    print(json.dumps(diagnostic),flush=True)
    if args.diagnose_fp32:
        torch.testing.assert_close(cpu[1][1],cpu[0][1],rtol=1e-4,atol=2e-5)
    torch.testing.assert_close(gate[1][1],gate[0][1],rtol=1e-4,atol=2e-5)
    err = difference(gate[0][1],gate[1][1])["max_absolute"]
    del rgb
    multi.train()
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    with torch.autocast("cuda",dtype=torch.float16) if cuda else nullcontext():
        logits = aligned_logits(multi, x)
    assert logits.shape == (len(x),2,*GRID)
    gt = torch.zeros_like(logits[:,0],dtype=torch.bool)
    gt[:,::2,::2] = True
    loss = segmentation_terms(logits, gt, "focal-dice")[0]
    if cuda:
        torch.amp.GradScaler("cuda",enabled=True).scale(loss).backward()
    else:
        loss.backward()
    grad = multi.get_parameter(PROJECTION).grad[:,3:]
    channel_norms = grad.abs().sum(dim=(0,2,3))
    assert loss.isfinite() and grad.isfinite().all() and (channel_norms>0).all()
    if cuda:
        torch.cuda.synchronize(device)
    print(json.dumps(dict(input_shape=list(x.shape), output_shape=list(logits.shape),
                          max_fp32_raw_logit_error=err, loss=float(loss.detach()),
                          extra_channel_gradient_min=float(channel_norms.min()),
                          peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for mode, action in (("expand",expand),("normalize",normalization_stats),("train",run_training),("smoke",smoke)):
        command = commands.add_parser(mode)
        command.set_defaults(action=action)
        if mode in {"expand","train","smoke"}:
            command.add_argument("--t02-config",type=Path,required=True)
        if mode in {"expand","smoke"}:
            command.add_argument("--rgb-initial",type=Path,required=True)
        if mode in {"train","smoke"}:
            command.add_argument("--initial-state",type=Path,required=True)
        if mode != "smoke":
            command.add_argument("--out",type=Path,required=True)
        if mode in {"train","normalize"}:
            command.add_argument("--split",type=Path,default=SEGFORMER/"data_split.csv")
            command.add_argument("--npz-dir",type=Path,required=True)
        if mode == "train":
            for name in ("masks","val-masks","normalization-manifest"):
                command.add_argument(f"--{name}",type=Path,required=True)
        if mode == "smoke":
            command.add_argument("--device",choices=("cuda","cpu"),default="cuda")
            command.add_argument("--diagnose-fp32",action="store_true",
                                 help="Compare CUDA default, CUDA IEEE and CPU FP32 on identical inputs")
    args = parser.parse_args()
    if getattr(args,"out",None) and args.out.exists():
        parser.error("Choose a new output path")
    args.action(args)


if __name__ == "__main__":
    main()
