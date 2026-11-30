"""Build and validate Train-only weights using the official RGB mask loader."""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

SEGFORMER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SEGFORMER))
from dataset import GRID, TrainingMasks, split_ids

RULE = "train-polygon-area-max-4-2-1-gt-gated/v1"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_weight_map(gt, polygons):
    result = np.ones(gt.size, dtype=np.uint8)
    for pixels in polygons:
        size = len(pixels)
        weight = 4 if size < 1000 else 2 if size < 5000 else 1
        np.maximum.at(result, pixels, weight)
    result[~np.asarray(gt, dtype=bool).ravel()] = 1
    return result.reshape(gt.shape)


def read_annotations(path, train):
    result = {}
    digest_rows = hashlib.sha256()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(stream)
        keys = next(csv.reader([header]))
        digest_rows.update(header.replace("\r\n", "\n").encode())
        for line in stream:
            identifier = line.split(",", 1)[0].strip().strip('"')
            if identifier not in train:
                continue
            fields = next(csv.reader([line], strict=True))
            if len(fields) != len(keys):
                raise ValueError(f"Invalid annotation row {identifier}")
            row = dict(zip(keys, fields))
            name = train[identifier]
            if (name in result or Path(row["Image Name"]).stem.casefold() != name
                    or (int(row["Height"]), int(row["Width"])) != (1024, 1536)):
                raise ValueError(f"Inconsistent or duplicate Train annotation for {name}")
            polygons = ast.literal_eval(row["Polygons"])
            if not isinstance(polygons, list):
                raise ValueError(f"Expected Polygon list for {name}")
            result[name] = polygons
            digest_rows.update(line.replace("\r\n", "\n").encode())
    if result.keys() != set(train.values()):
        raise ValueError("Train annotation IDs are incomplete")
    return result, digest_rows.hexdigest()


def mask_digest(mask):
    return hashlib.sha256(np.asarray(mask, dtype=np.uint8).tobytes()).hexdigest()


class WeightMaps:
    def __init__(self, folder, names, split, masks):
        self.folder = folder
        self.manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        self.files = self.manifest["files"]
        if (self.manifest["rule"] != RULE or self.manifest["grid_hw"] != list(GRID)
                or self.manifest["split_sha256_lf"] != split_digest(split)
                or self.files.keys() != set(names)
                or {p.name for p in folder.glob("*.npy")} != {f"{name}.npy" for name in names}):
            raise ValueError("Weight Map manifest, fixed split or file list mismatch")
        for name in names:
            path = folder / f"{name}.npy"
            gt = masks.read(name)
            if digest(path) != self.files[name]["sha256"] or mask_digest(gt) != self.files[name]["binary_gt_sha256"]:
                raise ValueError(f"Weight Map or prepared Binary GT hash mismatch: {name}")
            weights = self.read(name)
            if weights.shape != GRID or weights.dtype != np.uint8 or not np.isin(weights, (1, 2, 4)).all() or np.any(weights[~gt] != 1):
                raise ValueError(f"Invalid Weight Map: {name}")

    def read(self, name):
        return np.load(self.folder / f"{name}.npy", allow_pickle=False)


def split_digest(split):
    return hashlib.sha256(split.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def generate(args):
    evaluator = SEGFORMER.parent / "common_evaluator"
    sys.path.insert(0, str(evaluator))
    from assets import LABELS, rasterize

    names = split_ids(args.split)["train"]
    with args.split.open(encoding="utf-8-sig", newline="") as stream:
        train = {r["image_id"]: r["filename"] for r in csv.DictReader(stream) if r["split"] == "train"}
    if len(train) != 374 or set(train.values()) != set(names):
        raise ValueError("Expected 374 unique Train IDs")
    annotations, annotation_hash = read_annotations(args.annotations, train)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    masks = TrainingMasks(args.masks, names)
    try:
        with TemporaryDirectory(dir=args.out.parent) as tmp:
            stage = Path(tmp) / "maps"
            stage.mkdir()
            files = {}
            for name in names:
                gt = masks.read(name)
                for polygon in annotations[name]:
                    if polygon["Label"] not in LABELS:
                        raise ValueError(f"Unknown Polygon label: {name}")
                regions = (rasterize(p["Points"], f"{name}:p{i}") for i, p in enumerate(annotations[name], 1))
                path = stage / f"{name}.npy"
                np.save(path, build_weight_map(gt, regions), allow_pickle=False)
                files[name] = {"sha256": digest(path), "binary_gt_sha256": mask_digest(gt)}
            manifest = dict(rule=RULE, grid_hw=list(GRID), split_sha256_lf=split_digest(args.split),
                            train_annotations_sha256=annotation_hash, evaluator_assets_sha256=digest(evaluator / "assets.py"),
                            files=files)
            (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            WeightMaps(stage, names, args.split, masks)
            stage.rename(args.out)
    finally:
        masks.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("split", "annotations", "masks", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    generate(parser.parse_args())
