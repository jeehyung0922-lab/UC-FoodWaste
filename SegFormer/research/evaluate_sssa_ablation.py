"""Compare M02 Epoch 20 sensor modes at fixed and reselected thresholds."""
import argparse
import csv
import hashlib
from itertools import groupby
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "common_evaluator"))
from assets import load_bundle, load_probability, match_maps, sha
from engine import evaluate, verify_metadata
from metrics import pixel_metrics, region_metric, sweep

ACTIVE = {"full": ["rgb", "msi", "thermal"], "no_msi": ["rgb", "thermal"],
          "no_thermal": ["rgb", "msi"], "rgb_only": ["rgb"]}
PAIRS = (("full", "no_msi"), ("full", "no_thermal"), ("full", "rgb_only"),
         ("no_thermal", "rgb_only"), ("no_msi", "rgb_only"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_save(path, data):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def fixed_metrics(maps, bundle, pixels, threshold):
    by_image = {name: list(items) for name, items in
                groupby(sorted(bundle["regions"], key=lambda r: r["filename"]), key=lambda r: r["filename"])}
    image_counts, region_rows = [], []
    for image in bundle["images"]:
        name = image["filename"]
        regions = by_image.get(name, [])
        counts, hits = sweep(load_probability(maps[name]), pixels[f"g_{name}"],
                             [pixels[r["key"]] for r in regions], np.array([threshold], dtype=np.float32))
        image_counts.append((image["group"], counts[0]))
        for r, hit in zip(regions, hits, strict=True):
            n = int(hit[0])
            region_rows.append(dict(**r, group=image["group"], overlap_px=n, overlap=n/r["area"],
                                    detected=n*10 >= r["area"]))
    return image_counts, sorted(region_rows, key=lambda r: r["id"])


def summarize_regions(records):
    n, recall, spro = region_metric(np.array([int(r["overlap_px"]) for r in records], dtype=np.int64),
                                     np.array([int(r["area"]) for r in records], dtype=np.int64))
    return dict(regions=len(records), detected_regions=n, region_recall=recall, spro=spro)


def strata(records):
    yield "size", "<1000", [r for r in records if int(r["area"]) < 1000]
    yield "size", "<5000", [r for r in records if int(r["area"]) < 5000]
    for name in sorted({r["label"] for r in records}):
        yield "material", name, [r for r in records if r["label"] == name]


def report(stage, results, details, totals, threshold=None):
    stage.mkdir()
    summary, subsets, groups, changes = [], [], [], []
    for mode in ACTIVE:
        summary.append(dict(mode=mode, **results[mode]))
        for kind, category, subset in strata(details[mode]):
            subsets.append(dict(mode=mode, dimension=kind, category=category, **summarize_regions(subset)))
        groups.extend(dict(mode=mode, **row) for row in totals[mode])
        csv_save(stage / f"{mode}_regions.csv", details[mode])
    for a, b in PAIRS:
        source = {r["id"]: r for r in details[a]}
        target = {r["id"]: r for r in details[b]}
        if source.keys() != target.keys() or len(source) != 242:
            raise ValueError("Region IDs differ between modes")
        for rid, from_region in source.items():
            after = target[rid]
            was, now = (r["detected"] in (True, "True") for r in (from_region, after))
            status = {(True, True): "both_detect", (True, False): "new_miss",
                      (False, True): "new_detection", (False, False): "common_miss"}[was, now]
            changes.append(dict(source=a, target=b, id=rid, status=status, area=after["area"], material=after["label"],
                                group=after["group"], from_overlap=from_region["overlap"], to_overlap=after["overlap"]))
    for name, rows in (("summary", summary), ("size_material", subsets), ("groups", groups), ("region_pairs", changes)):
        csv_save(stage / f"{name}.csv", rows)
    (stage / "scope.json").write_text(json.dumps(dict(provisional=True, fixed_threshold=threshold,
        interpretation="Inference-time sensor removal from a single model trained on all 19 channels.",
        source_runs=["full", "no_msi", "no_thermal", "rgb_only"]), indent=2)+"\n", encoding="utf-8")


def compare(modes, assets, out, *, experiment="SF-MM-M02", expected_threshold=None):
    asset, bundle, pixels = load_bundle(assets)
    if len(bundle["images"]) != 84 or len(bundle["regions"]) != 242:
        raise ValueError("Expected fixed Validation (84 images, 242 regions)")
    paths = {mode: modes / mode / "probabilities" for mode in ACTIVE}
    data = {mode: verify_metadata(path / "input_metadata.json") for mode, path in paths.items()}
    contract = ("weights_sha256", "config_sha256", "input_spec_sha256", "validation_ids_sha256",
                "input_npz_sha256", "sources", "grid")
    npz_paths = {image["filename"] for image in bundle["images"]}
    val_sha = hashlib.sha256(("\n".join(sorted(npz_paths)) + "\n").encode()).hexdigest()
    if set(data["full"]["input_npz_sha256"]) != npz_paths:
        raise ValueError("Export input fingerprint does not cover the fixed Validation set")
    for mode, meta in data.items():
        if (meta["mode"] != mode or meta["epoch"] != 20 or meta["active_modalities"] != ACTIVE[mode]
                or any(meta[k] != data["full"][k] for k in contract)
                or meta["validation_ids_sha256"] != val_sha):
            raise ValueError(f"Mode or shared export contract mismatch: {mode}")
    matched = {mode: match_maps(path, bundle["images"]) for mode, path in paths.items()}
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "reports"
        stage.mkdir()
        controlled = stage / "common_evaluator"
        summaries, detail, groups = {}, {}, {}
        for mode, path in paths.items():
            target = controlled / mode
            summaries[mode] = evaluate(f"{experiment} Epoch 20 {mode}", path, assets, target)
            detail[mode] = csv_rows(target / "per_region_metrics.csv")
            groups[mode] = csv_rows(target / "group_metrics.csv")
        report(stage / "fpr_controlled", summaries, detail, groups)
        threshold = summaries["full"]["selected_threshold"]
        if expected_threshold is not None and threshold != expected_threshold:
            raise ValueError(f"Full Threshold {threshold} differs from reference {expected_threshold}")
        fixed, detail, groups = {}, {}, {}
        with np.load(pixels, allow_pickle=False) as archive:
            for mode, maps in matched.items():
                counts, detail[mode] = fixed_metrics(maps, bundle, archive, threshold)
                def aggregate(groups_to_include):
                    confusion = np.sum([row for group, row in counts if group in groups_to_include], axis=0)
                    regions = [r for r in detail[mode] if r["group"] in groups_to_include]
                    return {**pixel_metrics(*confusion), **summarize_regions(regions)}
                fixed[mode] = dict(threshold=threshold, **aggregate("ABCD"))
                fixed[mode]["above_fpr_cap"] = fixed[mode]["pixel_fpr"] > .02
                groups[mode] = [dict(group=group, **aggregate(group)) for group in "ABCD"]
        for key in ("tp", "fp", "fn", "tn", "detected_regions", "region_recall", "spro"):
            if not np.isclose(fixed["full"][key], summaries["full"][key], rtol=0, atol=1e-15):
                raise ValueError(f"Fixed full result must equal Common Evaluator full result: {key}")
        report(stage / "fixed_threshold", fixed, detail, groups, threshold)
        provenance = dict(asset=asset, assets_sha256=sha(assets / "asset_manifest.json"),
                          weights_sha256=data["full"]["weights_sha256"],
                          common_manifests={m: sha(controlled / m / "evaluation_manifest.json") for m in ACTIVE})
        (stage / "evaluation_manifest.json").write_text(json.dumps(provenance, indent=2)+"\n", encoding="utf-8")
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("modes", "assets", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    compare(args.modes, args.assets, args.out)
