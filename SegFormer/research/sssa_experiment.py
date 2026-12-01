"""Prepare, verify, train and export the fixed SF-MM-M02 experiment."""
import argparse
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
from torch.nn.functional import interpolate
from torch.utils.data import DataLoader

from early_fusion import (GRID, MODALITIES, MM_CONTROL, PROJECTION, configure_inputs,
                          load_normalization, read_json, validate_normalization)
from sssa_stem import MODES, STEM_SPEC
from train_rgb_loss import SEGFORMER, SEED, digest, git_state, split_digest, train, write_json

CONTROL = {**MM_CONTROL, "model": "S-SSA-SegFormer-B0", "fusion": STEM_SPEC["name"]}
INIT = {"seed": SEED, "scope": "torch.random.fork_rng(devices=[]), CPU construction",
        "policy": "New Stem uses PyTorch Conv/Linear reset_parameters and BatchNorm defaults; "
                  "all other parameters and buffers are copied exactly from M01 initial state."}
REMOVED = {PROJECTION, PROJECTION.removesuffix(".weight") + ".bias"}


def baseline(path):
    config = read_json(path)
    if (config["experiment"] != "SF-MM-M01" or config["controls"] != MM_CONTROL or config["epochs"] != 20
            or config["loss"] != "focal-dice" or config["gamma"] != 2 or config["optimizer_initial_state"] != "empty"
            or (config["alpha_fp"], config["beta_fn"], config["smoothing"]) != (.3, .7, .5)
            or config["weight_map_manifest_sha256"] is not None):
        raise ValueError("Expected recorded SF-MM-M01 controls")
    return config


def verify_files(folder, identity):
    if set(identity["files"]) != {"config.json", "model.safetensors"}:
        raise ValueError("Unexpected checkpoint file list")
    for name, sha in identity["files"].items():
        if digest(folder / name) != sha:
            raise ValueError(f"Checkpoint hash mismatch: {name}")


def verify_transfer(source, target):
    new_prefix = PROJECTION.removesuffix("weight")
    if set(source) - set(target) != REMOVED or any(not n.startswith(new_prefix) for n in set(target) - set(source)):
        raise ValueError("Unexpected state keys during Stem replacement")
    for name in set(source) - REMOVED:
        if source[name].dtype != target[name].dtype or not torch.equal(source[name], target[name]):
            raise ValueError(f"Preserved tensor differs: {name}")


def initialize(args):
    from segformer import LABELS, check_b0
    from transformers import SegformerForSemanticSegmentation
    from sssa_model import SSSASegFormer

    recorded = baseline(args.m01_config)
    identity = read_json(args.m01_initial / "initial_state.json")
    if identity != recorded["initial_state"]:
        raise ValueError("M01 initial state differs from training record")
    verify_files(args.m01_initial, identity)
    args.out = args.out.resolve()
    with torch.random.fork_rng(devices=[]):
        source, details = SegformerForSemanticSegmentation.from_pretrained(
            args.m01_initial, local_files_only=True, use_safetensors=True, output_loading_info=True)
        check_b0(source.config)
        if any(details.values()) or source.config.num_channels != 19 or source.config.label2id != LABELS:
            raise ValueError(f"Incompatible M01 initial state: {details}")
        config = deepcopy(source.config)
        config.sssa_stem = STEM_SPEC
        config._name_or_path = "sf-mm-m02-initial-state"
        # Seed the CPU generator only. CUDA RNGs are outside this construction.
        torch.random.default_generator.manual_seed(SEED)
        model = SSSASegFormer(config)
        state = source.state_dict()
        model.load_state_dict({**model.state_dict(), **{k: v for k, v in state.items() if k not in REMOVED}},
                              strict=True)
        verify_transfer(state, model.state_dict())
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.out.parent) as tmp:
            stage = Path(tmp) / "initial"
            model.save_pretrained(stage, safe_serialization=True)
            loaded = SSSASegFormer.from_pretrained(stage)
            verify_transfer(state, loaded.state_dict())
            loaded_state = loaded.state_dict()
            for name, value in model.state_dict().items():
                torch.testing.assert_close(loaded_state[name], value, rtol=0, atol=0)
            test_input = torch.randn(2, 19, 32, 32)
            with torch.inference_mode():
                expected = model.eval()(test_input).logits
                actual = loaded(test_input).logits
                if not expected.isfinite().all():
                    raise ValueError("Initial forward produced non-finite logits")
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            write_json(stage / "initial_state.json", dict(controls=CONTROL, architecture=STEM_SPEC,
                initialization=INIT, m01_initial_files=identity["files"], git=git_state(),
                files={name: digest(stage / name) for name in ("config.json", "model.safetensors")}))
            stage.rename(args.out)


def initial_identity(folder, recorded):
    identity = read_json(folder / "initial_state.json")
    if (identity["controls"] != CONTROL or identity["architecture"] != STEM_SPEC
            or identity["initialization"] != INIT or identity["m01_initial_files"] != recorded["initial_state"]["files"]):
        raise ValueError("M02 initial state does not correspond to M01")
    verify_files(folder, identity)
    return identity


def run_training(args):
    import transformers
    from sssa_model import SSSASegFormer

    recorded = baseline(args.m01_config)
    if (torch.__version__, torch.version.cuda, transformers.__version__) != (
            recorded["torch"], recorded["cuda"], recorded["transformers"]):
        raise ValueError("Use the existing M01 Torch/CUDA/Transformers environment")
    if split_digest(args.split) != recorded["split_sha256_lf"]:
        raise ValueError("Split differs from M01")
    if digest(args.normalization_manifest) != recorded["normalization_manifest_sha256"]:
        raise ValueError("Use the original M01 Train-only normalization manifest")
    configure_inputs(args)
    args.experiment, args.loss, args.weight_maps = "SF-MM-M02", "focal-dice", None
    for name in ("epochs", "gamma", "alpha_fp", "beta_fn", "smoothing"):
        setattr(args, name, recorded[name])
    args.expected_data_sha256 = recorded["data_sha256"]
    train(args, modalities=MODALITIES, controls=CONTROL, model_class=SSSASegFormer, record_gpu_memory=True,
          state_validator=lambda folder: initial_identity(folder, recorded),
          prepared_normalization=lambda sensor, names: load_normalization(
              args.normalization_manifest, args.split, sensor, names))


@torch.inference_mode()
def export(args):
    from segformer import (LABELS, SPLIT_SHA, VAL_SHA, Samples, SensorInputs, aligned_logits,
                           check_b0, destination, select_device, split_ids)
    from sssa_model import SSSASegFormer

    if args.mode != "full" and args.checkpoint.name != "epoch_020":
        raise ValueError("Sensor removal uses the Epoch 20 checkpoint")
    destination(args.out)
    configure_inputs(args)
    names = sorted(split_ids(args.split)["val"])
    spec = read_json(args.checkpoint / "input_spec.json")
    weights = args.checkpoint / "model.safetensors"
    if (spec["split_sha256_lf"] != SPLIT_SHA or spec["validation_ids_sha256"] != VAL_SHA
            or spec["grid_hw"] != list(GRID) or spec["label2id"] != LABELS or len(names) != 84
            or spec["architecture"] != STEM_SPEC or spec["initialization"] != INIT
            or spec["modalities"] != list(MODALITIES) or spec["weights_sha256"] != digest(weights)):
        raise ValueError("Incompatible M02 checkpoint input spec or weights")
    validate_normalization(spec["normalization"])
    inputs = SensorInputs(args, list(MODALITIES), names)
    if inputs.source_info() != spec["sources"]:
        raise ValueError("Input sources differ from the original checkpoint spec")
    input_hashes = {name: digest(inputs.packed_files[name]) for name in names}
    if input_hashes != spec["validation_npz_sha256"]:
        raise ValueError("Validation NPZ differ from the training run")
    model = SSSASegFormer.from_pretrained(args.checkpoint)
    check_b0(model.config)
    if model.config.label2id != LABELS:
        raise ValueError("Model class mapping differs from the checkpoint spec")
    device = select_device(args.device)
    model.float().to(device).eval()
    loader = DataLoader(Samples(inputs, names, spec["normalization"]), batch_size=2, num_workers=0)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / "maps"
        stage.mkdir()
        seen = []
        forward_seconds = 0.0
        for tensor, ids in loader:
            tensor = tensor.to(device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            logits = (aligned_logits(model, tensor) if args.mode == "full" else
                      interpolate(model.ablated_logits(tensor, args.mode), size=GRID,
                                  mode="bilinear", align_corners=False))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            forward_seconds += time.perf_counter() - start
            probabilities = logits.softmax(dim=1)[:, 1].cpu().numpy()
            for name, probability in zip(ids, probabilities):
                if not np.isfinite(probability).all() or not ((probability > 0) & (probability < 1)).any():
                    raise ValueError(f"{name}: expected finite continuous probabilities")
                np.save(stage / f"{name}.npy", np.ascontiguousarray(probability, dtype=np.float32), allow_pickle=False)
            seen.extend(ids)
        if seen != names or digest(weights) != spec["weights_sha256"]:
            raise ValueError("Export IDs or checkpoint hash changed")
        write_json(stage / "input_metadata.json", dict(
            positive_class="Contaminant", grid="ucfw-val-512x768-aligned", quantity="probability", thresholded=False,
            probability_method="Float32 eval, full-frame aligned normalized inputs, bilinear logits to 512x768 "
                               "(align_corners=False), class softmax and channel 1 selection. Disabled branches "
                               "are skipped and replaced with exact zero features before Fusion.",
            modalities=list(MODALITIES), active_modalities=list(MODES[args.mode]), mode=args.mode,
            sources=inputs.source_info(), weights_sha256=spec["weights_sha256"], validation_ids_sha256=VAL_SHA,
            input_npz_sha256=input_hashes, epoch=int(args.checkpoint.name.removeprefix("epoch_")),
            config_sha256=digest(args.checkpoint / "config.json"),
            input_spec_sha256=digest(args.checkpoint / "input_spec.json"),
            parameters=spec["parameters"], inference_ms=1000*forward_seconds/len(seen),
            timing_scope="Batch 2, FP32 forward and logits alignment; includes first batch; excludes transfer, softmax and I/O"))
        stage.rename(args.out)


@torch.inference_mode()
def benchmark(args):
    from segformer import aligned_logits, select_device
    from sssa_model import SSSASegFormer
    from transformers import SegformerForSemanticSegmentation

    device = select_device(args.device)
    x = torch.randn(2, 19, *GRID, generator=torch.Generator().manual_seed(SEED)).to(device)
    results = {}
    for name, folder, cls in (("M01", args.m01_checkpoint, SegformerForSemanticSegmentation),
                              ("M02", args.m02_checkpoint, SSSASegFormer)):
        weight_sha = digest(folder / "model.safetensors")
        spec = read_json(folder / "input_spec.json")
        if folder.name != "epoch_020" or spec["weights_sha256"] != weight_sha:
            raise ValueError("Expected recorded Epoch 20 weights")
        model, details = cls.from_pretrained(folder, local_files_only=True, use_safetensors=True, output_loading_info=True)
        if any(details.values()) or model.config.num_channels != 19:
            raise ValueError(f"Invalid {name} model")
        model.float().to(device).eval()
        for _ in range(3):
            aligned_logits(model, x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for _ in range(10):
            aligned_logits(model, x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ms = 1000 * (time.perf_counter() - start) / 20
        results[name] = dict(weights_sha256=weight_sha, forward_ms_per_image=ms,
            parameters=sum(p.numel() for p in model.parameters()),
            stem_parameters=sum(p.numel() for p in model.segformer.encoder.patch_embeddings[0].proj.parameters()),
            inference_peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
        del model
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, dict(device=str(device), torch=torch.__version__, scope="FP32 aligned full forward; "
        "batch 2, synthetic 512x768, 3 warmups, 10 measured calls, no transfer or I/O",
        synthetic_input_sha256=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest(), results=results))


def smoke(args):
    from segformer import aligned_logits, select_device
    from losses import segmentation_terms
    from sssa_model import SSSASegFormer
    from test_sssa import verify_modes

    recorded = baseline(args.m01_config)
    identity = initial_identity(args.initial_state, recorded)
    model = SSSASegFormer.from_pretrained(args.initial_state)
    device = select_device(args.device)
    model.to(device)
    verify_modes(model, torch.randn(2, 19, 32, 32, device=device))
    if digest(args.initial_state / "model.safetensors") != identity["files"]["model.safetensors"]:
        raise ValueError("Inference changed checkpoint hash")
    cuda = device.type == "cuda"
    model.train()
    tensor = torch.randn(2, 19, *(GRID if cuda else (32, 32)), device=device)
    target = torch.zeros((2, *GRID), dtype=torch.bool, device=device)
    target[:, ::2, ::2] = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-5, weight_decay=.01)
    assert {id(p) for g in optimizer.param_groups for p in g["params"]} == {id(p) for p in model.parameters()}
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    with torch.autocast("cuda", dtype=torch.float16) if cuda else nullcontext():
        logits = aligned_logits(model, tensor)
    loss = segmentation_terms(logits, target, "focal-dice", gamma=2)[0]
    assert logits.shape == (2, 2, *GRID) and torch.isfinite(loss)
    if cuda:
        torch.amp.GradScaler("cuda").scale(loss).backward()
        torch.cuda.synchronize(device)
    else:
        loss.backward()
    stem = model.segformer.encoder.patch_embeddings[0].proj
    from test_sssa import verify_gradients
    verify_gradients(stem)
    print(json.dumps(dict(input=list(tensor.shape), logits=list(logits.shape), loss=float(loss.detach()),
                          parameters=sum(p.numel() for p in model.parameters()),
                          stem_parameters=sum(p.numel() for p in stem.parameters()), modes_verified=True,
                          peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if cuda else None)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, action, paths in (
        ("initialize", initialize, ("m01-config", "m01-initial", "out")),
        ("train", run_training, ("m01-config", "initial-state", "normalization-manifest", "npz-dir", "masks", "val-masks", "out")),
        ("export", export, ("checkpoint", "npz-dir", "out")),
        ("smoke", smoke, ("m01-config", "initial-state")),
        ("benchmark", benchmark, ("m01-checkpoint", "m02-checkpoint", "out")),
    ):
        command = commands.add_parser(name)
        command.set_defaults(action=action)
        for path in paths:
            command.add_argument(f"--{path}", type=Path, required=True)
        if name in ("train", "export"):
            command.add_argument("--split", type=Path, default=SEGFORMER / "data_split.csv")
        if name in ("export", "smoke", "benchmark"):
            command.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        if name == "export":
            command.add_argument("--mode", choices=MODES, default="full")
    args = parser.parse_args()
    if getattr(args, "out", None) and args.out.exists():
        parser.error("Choose a new output directory")
    args.action(args)


if __name__ == "__main__":
    main()
