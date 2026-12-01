"""Export M01 Epoch 20 Validation maps after neutralizing normalized sensor channels."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from early_fusion import GRID, MODALITIES, MM_CONTROL, configure_inputs, read_json, validate_normalization
from build_train_weight_maps import digest, mask_digest, split_digest
from sssa_stem import MODES
from train_rgb_loss import write_json

CHANNELS = {"msi": slice(3, 18), "thermal": slice(18, 19)}
POLICY = "Set inactive channels to exact zero after normalization and before the unchanged 19-channel projection."


def mask_input(tensor, mode="full"):
    if tensor.ndim != 4 or tensor.shape[1] != 19:
        raise ValueError("Expected NCHW with 19 channels ordered RGB, MSI, Thermal")
    active = MODES[mode]
    if mode == "full":
        return tensor
    masked = tensor.clone()
    for sensor, channels in CHANNELS.items():
        if sensor not in active:
            masked[:, channels] = 0
    return masked


def assert_full(reference, regenerated, names, report):
    expected = {f"{n}.npy" for n in names}
    if any({f.name for f in path.glob("*.npy")} != expected for path in (reference, regenerated)):
        raise ValueError("Full exports must cover the same exact Validation IDs")
    mismatches = []
    for name in names:
        x, y = (path / f"{name}.npy" for path in (reference, regenerated))
        if digest(x) != digest(y):
            a, b = (np.load(f, allow_pickle=False) for f in (x, y))
            item = dict(image=name, reference_sha256=digest(x), new_sha256=digest(y),
                        reference_shape=list(a.shape), new_shape=list(b.shape),
                        reference_dtype=str(a.dtype), new_dtype=str(b.dtype))
            if a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all():
                item.update(unequal_pixels=int(np.count_nonzero(a != b)), max_abs=float(np.max(np.abs(a-b))))
            mismatches.append(item)
    if mismatches:
        write_json(report, dict(mismatches=mismatches))
        raise ValueError(f"{len(mismatches)} Full maps differ (SHA-256). Details: {report}")


def provenance(args, names, dataset, spec):
    from dataset import TrainingMasks

    run = read_json(args.run / "run_config.json")
    norm = read_json(args.normalization)
    if (args.checkpoint != args.run / "checkpoints/epoch_020" or run["experiment"] != "SF-MM-M01"
            or run["controls"] != MM_CONTROL or spec["modalities"] != list(MODALITIES)
            or run["split_sha256_lf"] != split_digest(args.split)
            or norm["split_sha256_lf"] != run["split_sha256_lf"]
            or digest(args.normalization) != run["normalization_manifest_sha256"]
            or spec["normalization"] != norm["normalization"]
            or dataset.inputs.source_info() != spec["sources"] or spec["sources"] != norm["sources"]):
        raise ValueError("Mismatch with M01 run, checkpoint, source or normalization contract")
    validate_normalization(spec["normalization"])
    import csv
    with (args.run / "epochs.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 20 or rows[-1]["epoch"] != "20" or rows[-1]["checkpoint_sha256"] != spec["weights_sha256"]:
        raise ValueError("Epoch 20 weights differ from epochs.csv")
    reference = read_json(args.reference / "input_metadata.json")
    keys = ("weights_sha256", "validation_ids_sha256", "sources", "modalities")
    if any(spec[k] != reference[k] for k in keys):
        raise ValueError("Original Full input contract differs from checkpoint")
    hashes = {}
    fingerprint = hashlib.sha256()
    masks = TrainingMasks(args.masks, names)
    try:
        for name, path in dataset.inputs.packed_files.items():
            hashes[name] = digest(path)
            fingerprint.update(f"{name}:{hashes[name]}:{mask_digest(masks.read(name))}\n".encode())
    finally:
        masks.close()
    if fingerprint.hexdigest() != run["data_sha256"]["val"] or set(hashes) != set(names):
        raise ValueError("Validation NPZ/GT fingerprint differs from M01 training")
    return dict(weights_sha256=spec["weights_sha256"], config_sha256=digest(args.checkpoint/"config.json"),
                input_spec_sha256=digest(args.checkpoint/"input_spec.json"), sources=spec["sources"],
                input_npz_sha256=hashes, validation_ids_sha256=spec["validation_ids_sha256"],
                normalization=norm["normalization"], normalization_manifest_sha256=digest(args.normalization),
                validation_data_sha256=fingerprint.hexdigest(), epoch=20, modalities=list(MODALITIES),
                intervention=POLICY, architecture="early_channel_concat",
                reference_metadata_sha256=digest(args.reference/"input_metadata.json"),
                positive_class="Contaminant", grid="ucfw-val-512x768-aligned", quantity="probability", thresholded=False,
                probability_method="FP32 aligned SegFormer logits, softmax and foreground channel 1. " + POLICY)


@torch.inference_mode()
def verify_modes(model, x, aligned):
    if model.training:
        raise ValueError("Use eval mode")
    source = x.clone()
    state = {k:v.clone() for k,v in model.state_dict().items()}
    standard = aligned(model, x)
    for mode, active in MODES.items():
        tensor = mask_input(x, mode)
        assert tensor.shape == x.shape and torch.equal(tensor[:, :3], source[:, :3])
        for sensor, channels in CHANNELS.items():
            if sensor in active:
                assert torch.equal(tensor[:, channels], source[:, channels])
            else:
                assert not torch.count_nonzero(tensor[:, channels])
        result = aligned(model, tensor)
        assert result.shape == standard.shape and result.isfinite().all()
        if mode == "full":
            torch.testing.assert_close(result, standard, rtol=0, atol=0)
        probabilities = result.softmax(dim=1)[:,1]
        assert probabilities.isfinite().all() and ((probabilities>=0)&(probabilities<=1)).all()
    torch.testing.assert_close(aligned(model, mask_input(x)), standard, rtol=0, atol=0)
    assert torch.equal(x, source)
    assert all(torch.equal(v, state[k]) for k,v in model.state_dict().items())


@torch.inference_mode()
def run(args):
    from segformer import aligned_logits, destination, read_export_checkpoint, select_device, split_ids
    configure_inputs(args)
    args.checkpoint = args.run / "checkpoints/epoch_020"
    names = sorted(split_ids(args.split)["val"])
    if len(names) != 84:
        raise ValueError("Expected fixed Validation 84")
    model, dataset, spec = read_export_checkpoint(args.checkpoint, args, names)
    meta = provenance(args, names, dataset, spec)
    device = select_device(args.device)
    model.float().to(device).eval()
    loader = DataLoader(dataset, batch_size=2, num_workers=0)
    first, _ = next(iter(loader))
    verify_modes(model, first.to(device), aligned_logits)
    if args.command == "verify":
        print(f"Verified real checkpoint, Validation fingerprints and sensor modes ({device})")
        return
    destination(args.out)
    with TemporaryDirectory(dir=args.out.parent) as tmp:
        stage = Path(tmp)/"ablation"
        folders = {mode:stage/mode/"probabilities" for mode in MODES}
        for folder in folders.values():
            folder.mkdir(parents=True)
        seen = []
        for x, ids in loader:
            x = x.to(device)
            assert tuple(x.shape[1:]) == (19,*GRID)
            for mode, folder in folders.items():
                maps = aligned_logits(model, mask_input(x,mode)).softmax(dim=1)[:,1].cpu().numpy()
                for name, m in zip(ids,maps,strict=True):
                    if m.shape != GRID or not np.isfinite(m).all() or not ((m>0)&(m<1)).any() or m.min()<0 or m.max()>1:
                        raise ValueError(f"Invalid probability map: {name} ({mode})")
                    np.save(folder/f"{name}.npy",np.ascontiguousarray(m,dtype=np.float32),allow_pickle=False)
            seen.extend(ids)
        if seen != names or digest(args.checkpoint/"model.safetensors") != meta["weights_sha256"]:
            raise ValueError("Unexpected Validation IDs or changed checkpoint")
        assert_full(args.reference,folders["full"],names,args.out.with_name(args.out.name+"_full_mismatches.json"))
        for mode, folder in folders.items():
            write_json(folder/"input_metadata.json",dict(meta,mode=mode,active_modalities=list(MODES[mode])))
        stage.rename(args.out.resolve())
    print(f"Exported 4 x 84 maps; Full matched reference SHA-256: {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("verify","export"))
    for name in ("run","npz-dir","split","masks","normalization","reference"):
        parser.add_argument(f"--{name}",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args = parser.parse_args()
    if args.command == "export" and (args.out is None or args.out.exists()):
        parser.error("Export requires a new --out directory")
    run(args)
