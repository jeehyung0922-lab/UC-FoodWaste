"""Run controlled SegFormer-B0 RGB loss experiments using a shared initial state."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from build_train_weight_maps import SEGFORMER, WeightMaps, digest, mask_digest, split_digest
from losses import EXPERIMENT_LOSSES, segmentation_terms

SEED, BATCH = 42, 2
LR, WD = 6e-5, .01
CONTROL = dict(model="SegFormer-B0", modalities=["rgb"], grid_hw=[512, 768], seed=SEED,
               optimizer="AdamW", batch_size=BATCH, learning_rate=LR, weight_decay=WD,
               amp_float16=True, augmentation="none", shuffle=True, num_workers=0)


def seed_training(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    # PyTorch seeds the CPU and CUDA generators through this call.
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False


def git_state():
    root = SEGFORMER.parent
    return dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                working_tree_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=root).strip()))


def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def create_initial_state(args):
    from segformer import assemble_model
    from transformers import SegformerForImageClassification
    from huggingface_hub import hf_hub_download

    seed_training()
    encoder = Path(args.encoder)
    if encoder.is_dir():
        weight_name = "model.safetensors" if (encoder / "model.safetensors").is_file() else "pytorch_model.bin"
    else:
        weight_name = "pytorch_model.bin"
        paths = [Path(hf_hub_download(args.encoder, name, revision=args.encoder_revision,
                                      local_files_only=args.offline)) for name in ("config.json", weight_name)]
        encoder = paths[0].parent
        if encoder.name != args.encoder_revision or any(path.parent != encoder for path in paths):
            raise ValueError("Encoder files do not match the pinned snapshot")
    source_hashes = {name: digest(encoder / name) for name in ("config.json", weight_name)}
    source, details = SegformerForImageClassification.from_pretrained(
        encoder, local_files_only=True, use_safetensors=weight_name.endswith(".safetensors"),
        weights_only=True, output_loading_info=True
    )
    if any(details.values()):
        raise ValueError(f"Incompatible Encoder snapshot: {details}")
    model = assemble_model(source, 3, True)
    model.config._name_or_path = "shared-rgb-initial-state"
    args.out.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(args.out, safe_serialization=True)
    hashes = {name: digest(args.out / name) for name in ("config.json", "model.safetensors")}
    write_json(args.out / "initial_state.json", dict(controls=CONTROL, encoder=args.encoder,
               encoder_revision=args.encoder_revision, encoder_files=source_hashes, files=hashes, git=git_state()))


def initial_identity(folder):
    info = json.loads((folder / "initial_state.json").read_text(encoding="utf-8"))
    if info["controls"] != CONTROL or set(info["files"]) != {"config.json", "model.safetensors"}:
        raise ValueError("Shared initial state uses different controls or required files")
    for name, expected in info["files"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"Shared initial state hash mismatch: {name}")
    return info


class WeightedSamples(Dataset):
    def __init__(self, samples, weights):
        self.samples, self.weights = samples, weights

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        tensor, target = self.samples[index]
        return tensor, target, torch.from_numpy(self.weights.read(self.samples.names[index]))


class OrderAudit(Dataset):
    """Record actual train sample IDs in a single-worker loader."""
    def __init__(self, dataset):
        self.dataset = dataset
        self.seen = []

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        self.seen.append(self.dataset.names[index])
        return self.dataset[index]

    def epoch_digest(self):
        if sorted(self.seen) != sorted(self.dataset.names):
            raise ValueError("Train sample order does not cover the fixed split exactly once")
        result = hashlib.sha256(("\n".join(self.seen)+"\n").encode()).hexdigest()
        self.seen.clear()
        return result


def run_epoch(model, loader, args, aligned_logits, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    totals = np.zeros(3)
    seen = 0
    with torch.set_grad_enabled(training):
        for tensor, target, *extra in loader:
            tensor, target = tensor.to(device, non_blocking=True), target.to(device, non_blocking=True)
            weights = extra[0].to(device, non_blocking=True) if extra else None
            if args.loss == "size-aware-ce-dice" and not training:
                # Validation uses binary GT with unit weights, independent of Train maps.
                weights = torch.ones_like(target, dtype=torch.uint8)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=training):
                logits = aligned_logits(model, tensor)
            terms = segmentation_terms(logits, target, args.loss, weights, gamma=args.gamma,
                                       alpha_fp=args.alpha_fp, beta_fn=args.beta_fn, smoothing=args.smoothing)
            values = torch.stack(terms).detach()
            if not values.isfinite().all():
                raise ValueError("Non-finite train or validation loss")
            if training:
                scaler.scale(terms[0]).backward()
                scaler.step(optimizer)
                scaler.update()
            totals += values.cpu().numpy() * len(tensor)
            seen += len(tensor)
    return (totals / seen).tolist()


def train(args, *, modalities=("rgb",), prepared_normalization=None, state_validator=initial_identity,
          controls=CONTROL, model_class=None, record_gpu_memory=False):
    from segformer import (LABELS, SPLIT_SHA, VAL_SHA, Samples, SensorInputs, TrainingMasks,
                           aligned_logits, check_b0, fit_normalization, select_device, split_ids)
    from transformers import SegformerForSemanticSegmentation
    import transformers

    identity = state_validator(args.initial_state)
    split = split_ids(args.split)
    train_names, val_names = split["train"], sorted(split["val"])
    if len(train_names) != 374 or len(val_names) != 84:
        raise ValueError("Expected the fixed 374 Train and 84 Validation samples")
    device = select_device("cuda")
    for key, value in dict(rgb_dir=None, msi_dir=None, thermal_dir=None, rgb_order="rgb", rgb_scale=1.0).items():
        setattr(args, key, value)
    if modalities == ("rgb",):
        args.msi_bands = args.thermal_bands = None
    train_input, val_input = [SensorInputs(args, list(modalities), ids) for ids in (train_names, val_names)]
    train_masks = TrainingMasks(args.masks, train_names)
    try:
        # Use the flat approved binary mask folder for Validation.
        val_masks = TrainingMasks(args.val_masks, val_names)
        try:
            normalization = (fit_normalization(train_input, train_names) if prepared_normalization is None
                             else prepared_normalization(train_input, train_names))
            dataset = Samples(train_input, train_names, normalization, train_masks)
            if args.weight_maps:
                dataset = WeightedSamples(dataset, WeightMaps(args.weight_maps, train_names, args.split, train_masks))
            val_dataset = Samples(val_input, val_names, normalization, val_masks)
            fingerprints = {}
            val_npz_sha256 = {}
            for name, sensor, masks in (("train", train_input, train_masks), ("val", val_input, val_masks)):
                content = hashlib.sha256()
                for image_id, path in sensor.packed_files.items():
                    file_hash = digest(path)
                    content.update(f"{image_id}:{file_hash}:{mask_digest(masks.read(image_id))}\n".encode())
                    if record_gpu_memory and name == "val":
                        val_npz_sha256[image_id] = file_hash
                fingerprints[name] = content.hexdigest()
            expected = getattr(args, "expected_data_sha256", None)
            if expected is not None and fingerprints != expected:
                raise ValueError("Train/Validation input or mask fingerprints differ from the reference run")
            log_training(args, identity, device, dataset, val_dataset, train_input.source_info(),
                         normalization, LABELS, SPLIT_SHA, VAL_SHA, fingerprints, aligned_logits, check_b0,
                         model_class or SegformerForSemanticSegmentation, transformers.__version__, controls,
                         record_gpu_memory=record_gpu_memory, val_npz_sha256=val_npz_sha256)
        finally:
            val_masks.close()
    finally:
        train_masks.close()


def log_training(args, identity, device, dataset, val_dataset, sources, normalization,
                 labels, split_sha, val_sha, fingerprints, aligned_logits, check_b0, model_class, transformers_version,
                 controls=CONTROL, *, record_gpu_memory=False, val_npz_sha256=None):
    model, details = model_class.from_pretrained(args.initial_state, local_files_only=True,
                                                use_safetensors=True, output_loading_info=True)
    check_b0(model.config)
    if any(details.values()) or model.config.num_channels != val_dataset.num_channels or model.config.label2id != labels:
        raise ValueError(f"Incompatible shared checkpoint: {details}")
    model.to(device)
    requested_seed = getattr(args,"multiseed_seed",None)
    track_order = requested_seed is not None
    seed = requested_seed if track_order else SEED
    seed_training(seed)
    ordered_dataset = OrderAudit(dataset) if track_order else dataset
    loaders = [DataLoader(ds, batch_size=BATCH, shuffle=shuffle, num_workers=0, pin_memory=True,
                          generator=torch.Generator().manual_seed(seed))
               for ds, shuffle in ((ordered_dataset, True), (val_dataset, False))]
    optimizer = torch.optim.AdamW(model.parameters(), lr=getattr(args, "search_lr", LR), weight_decay=WD)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    assert not optimizer.state
    spec = dict(model="SegFormer-B0", modalities=controls["modalities"], grid_hw=[512, 768], label2id=labels,
                normalization=normalization, sources=sources, train_images=len(dataset),
                split_sha256_lf=split_sha, validation_ids_sha256=val_sha)
    if record_gpu_memory:
        spec.update(validation_npz_sha256=val_npz_sha256,
                    parameters=sum(p.numel() for p in model.parameters()),
                    stem_parameters=sum(p.numel() for p in model.segformer.encoder.patch_embeddings[0].proj.parameters()))
        if hasattr(model.config, "sssa_stem"):
            spec.update(architecture=model.config.sssa_stem, initialization=identity["initialization"])
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = dict(experiment=args.experiment, loss=args.loss, gamma=args.gamma, alpha_fp=args.alpha_fp,
               beta_fn=args.beta_fn, smoothing=args.smoothing, epochs=args.epochs, controls=controls,
               checkpoint_selection=None, initial_state=identity, optimizer_initial_state="empty",
               weight_map_manifest_sha256=digest(args.weight_maps / "manifest.json") if args.weight_maps else None,
               python=platform.python_version(), platform=platform.platform(), torch=torch.__version__,
               cuda=torch.version.cuda, transformers=transformers_version, gpu=torch.cuda.get_device_name(device),
               git=git_state(), split_sha256_lf=split_digest(args.split), data_sha256=fingerprints,
               evaluation_space="fixed Validation 84")
    if getattr(args, "normalization_manifest", None):
        cfg["normalization_manifest_sha256"] = digest(args.normalization_manifest)
    if record_gpu_memory:
        cfg.update(parameters=spec["parameters"], stem_parameters=spec["stem_parameters"])
    if getattr(args, "search_trial", None):
        cfg["search_trial"] = args.search_trial
        cfg["search_learning_rate"] = args.search_lr
    if track_order:
        cfg["multiseed"] = dict(seed=seed, shuffle_generator_seed=seed, num_workers=0,
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            cudnn_deterministic=torch.backends.cudnn.deterministic, cudnn_benchmark=torch.backends.cudnn.benchmark)
    write_json(args.out / "run_config.json", cfg)
    columns = ("epoch", "train_loss", "train_pixel_term", "train_overlap_term", "val_loss", "val_pixel_term",
               "val_overlap_term", "learning_rate", "train_seconds", "val_seconds", "checkpoint", "checkpoint_sha256")
    if record_gpu_memory:
        columns += ("train_peak_allocated_bytes", "val_peak_allocated_bytes")
    if track_order:
        columns += ("train_order_sha256",)
    with (args.out / "epochs.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        f.flush()
        for epoch in range(1, args.epochs + 1):
            lr = optimizer.param_groups[0]["lr"]
            if record_gpu_memory:
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            tr = run_epoch(model, loaders[0], args, aligned_logits, device, optimizer, scaler)
            torch.cuda.synchronize(device)
            train_seconds = time.perf_counter() - start
            if record_gpu_memory:
                train_peak = torch.cuda.max_memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
            start = time.perf_counter()
            va = run_epoch(model, loaders[1], args, aligned_logits, device)
            torch.cuda.synchronize(device)
            val_seconds = time.perf_counter() - start
            memory = (train_peak, torch.cuda.max_memory_allocated(device)) if record_gpu_memory else ()
            order = (ordered_dataset.epoch_digest(),) if track_order else ()
            checkpoint_path, checkpoint_hash = "", ""
            if epoch in getattr(args, "search_checkpoints", range(1, args.epochs + 1)):
                checkpoint = Path("checkpoints") / f"epoch_{epoch:03d}"
                target = args.out / checkpoint
                model.save_pretrained(target, safe_serialization=True)
                checkpoint_hash = digest(target / "model.safetensors")
                write_json(target / "input_spec.json", dict(spec, weights_sha256=checkpoint_hash))
                checkpoint_path = checkpoint.as_posix()
            writer.writerow((epoch, *tr, *va, lr, train_seconds, val_seconds, checkpoint_path, checkpoint_hash, *memory, *order))
            f.flush()
            print(f"Epoch {epoch}/{args.epochs} · train {tr[0]:.6f} · val {va[0]:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--create-initial-state", action="store_true")
    parser.add_argument("--encoder", default="nvidia/mit-b0")
    parser.add_argument("--encoder-revision")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--initial-state", type=Path)
    parser.add_argument("--experiment", choices=EXPERIMENT_LOSSES)
    parser.add_argument("--loss", choices=EXPERIMENT_LOSSES.values())
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--gamma", type=float, default=2)
    parser.add_argument("--alpha-fp", type=float, default=.3)
    parser.add_argument("--beta-fn", type=float, default=.7)
    parser.add_argument("--smoothing", type=float, default=.5)
    parser.add_argument("--batch-size", type=int, choices=[BATCH], default=BATCH)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--weight-maps", type=Path)
    parser.add_argument("--npz-dir", type=Path)
    parser.add_argument("--masks", type=Path)
    parser.add_argument("--val-masks", type=Path)
    parser.add_argument("--split", type=Path, default=SEGFORMER / "data_split.csv")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new --out directory")
    if args.create_initial_state:
        if not Path(args.encoder).is_dir() and (args.encoder != "nvidia/mit-b0" or not args.encoder_revision or len(args.encoder_revision) != 40
                                                or any(c not in "0123456789abcdef" for c in args.encoder_revision)):
            parser.error("The remote Encoder must be nvidia/mit-b0 with an immutable 40-character --encoder-revision")
        create_initial_state(args)
        return
    if (not all((args.initial_state, args.npz_dir, args.masks, args.val_masks))
            or args.epochs is None or args.epochs < 1
            or args.loss is None or EXPERIMENT_LOSSES.get(args.experiment) != args.loss):
        parser.error("Training requires paths, positive --epochs and matching --experiment/--loss")
    if (bool(args.weight_maps) != (args.experiment == "SF-RGB-T04")
            or not all(math.isfinite(x) for x in (args.gamma, args.alpha_fp, args.beta_fn, args.smoothing))
            or (args.gamma, args.alpha_fp, args.beta_fn, args.smoothing) != (2, .3, .7, .5)):
        parser.error("Use approved loss parameters and supply --weight-maps only for T04")
    train(args)


if __name__ == "__main__":
    main()
