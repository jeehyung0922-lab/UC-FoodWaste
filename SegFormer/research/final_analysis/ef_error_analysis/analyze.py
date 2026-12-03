"""Analyze saved Early Fusion Holdout predictions without model execution."""
from collections import Counter, defaultdict
import csv
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi

from ..statistics_analysis import MS, OUT as REPRODUCTION, ROOT

OUT = REPRODUCTION / "ef_error_analysis"
RGB = ROOT / "data/multimodal/test_images"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def size(area):
    return "tiny" if area < 1000 else "small" if area < 5000 else "large"


def panels(row, index, kind, gt, target, prob, packed):
    rgb = packed[..., [2, 1, 0]].astype("float32").clip(0, 1)
    pred = prob >= np.float32(row["threshold"])
    overlay = rgb.copy()
    for mask, color in ((pred & gt, [0, 1, .3]), (pred & ~gt, [1, .35, 0]), (~pred & gt, [.65, .4, 1])):
        overlay[mask] = .43 * rgb[mask] + .57 * np.array(color)
    ys, xs = np.where(target)
    crop = np.s_[max(0, ys.min()-45):ys.max()+46, max(0, xs.min()-45):xs.max()+46]
    for view, bounds in (("full", np.s_[:, :]), ("crop", crop)):
        fig = plt.figure(figsize=(17, 7.5), layout="constrained")
        grid = fig.add_gridspec(2, 10)
        items = [(rgb, "Original RGB", None), (gt, "Binary GT", "gray"),
                 (prob, "EF probability [0,1]", "magma"), (pred, "EF mask", "gray"),
                 (overlay, "TP / FP / FN", None)]
        for j, (array, title, cmap) in enumerate(items):
            ax = fig.add_subplot(grid[0, 2*j:2*j+2])
            im = ax.imshow(array[bounds], cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
            if j != 0:
                ax.contour(target[bounds], [.5], colors=["cyan"], linewidths=.65)
            if j == 2:
                fig.colorbar(im, ax=ax, shrink=.65)
            ax.set_title(title)
            ax.axis("off")
        for j, channel in enumerate((3, 10, 17, 18)):
            ax = fig.add_subplot(grid[1, 2*j+1:2*j+3])
            band = packed[..., channel].astype("float32")
            low, high = np.percentile(band, (2, 98))
            ax.imshow(band[bounds], cmap="gray", vmin=low, vmax=max(high, low + 1e-8), interpolation="nearest")
            ax.contour(target[bounds], [.5], colors=["cyan"], linewidths=.65)
            ax.set_title(f"{'Thermal' if channel == 18 else 'MSI'} index {channel}")
            ax.axis("off")
        details = (f"{row['region_id']} | {row['material']} | {row['area_px']} px | overlap {row['overlap_pct']:.2f}%"
                   if kind == "fn" else f"{row['image']} | component {row['component']} | {row['area_px']} FP px | {row['category']}")
        fig.suptitle(f"{details} | Seed {row['seed']} | frozen t={row['threshold']:.3f} | {view}")
        fig.supxlabel("Cyan: target outline    Green: TP    Orange: FP    Purple: FN")
        fig.savefig(OUT / f"{kind}_{index:02}_{view}.png", dpi=145)
        plt.close(fig)


def main():
    OUT.mkdir(parents=True)
    frozen_path = MS / "frozen_manifest.json"
    freeze = sha(frozen_path)
    assert freeze == read(MS / "freeze_seal.json")["sha256"]
    assets = MS / "holdout_assets"
    manifest_path = assets / "asset_manifest.json"
    manifest = read(manifest_path)
    for name in ("pixels.npz", "regions.json"):
        assert sha(assets / name) == manifest[name]
    bundle = read(assets / "regions.json")
    images = {x["filename"]: x for x in bundle["images"]}
    regions = defaultdict(list)
    for r in bundle["regions"]:
        regions[r["filename"]].append(r)
    assert len(images) == 84 and len(bundle["regions"]) == 260
    runs = {r["seed"]: r for r in read(frozen_path)["runs"] if r["model"] == "early_fusion"}
    assert set(runs) == set(range(43, 53))
    exports, results = {}, {}
    for seed, run in runs.items():
        folder = MS / run["folder"]
        path = folder / "holdout_result.json"
        assert sha(path) == read(folder / "status.json")["test_result_sha256"]
        result = read(path)
        assert result["threshold"] == run["threshold"] and result["freeze_sha256"] == freeze
        assert result["assets_sha256"] == sha(manifest_path)
        paths = [p for p in folder.glob("test_export_*/probabilities/export_manifest.json")
                 if sha(p) == result["export_manifest_sha256"]]
        assert len(paths) == 1
        spec = read(paths[0])
        assert set(spec["maps"]) == set(spec["npz"]) == set(images)
        exports[seed] = paths[0].parent, spec
        results[seed] = result
    fn, fp, image_rows, repeat_fp = [], [], [], []
    totals, denominators = Counter(), Counter()
    structure = np.ones((3, 3), dtype=bool)
    pixels = np.load(assets / "pixels.npz", allow_pickle=False)

    def mask(key):
        output = np.zeros((512, 768), dtype=bool)
        output.flat[pixels[key]] = True
        return output

    def probability(seed, image):
        folder, spec = exports[seed]
        return np.load(folder / f"{image}.npy", allow_pickle=False)

    lookup = {s: {r["id"]: r for r in d["regions"]} for s, d in results.items()}
    for image, item in images.items():
        gt = mask("g_" + image)
        bg = int((~gt).sum())
        distance = ndi.distance_transform_edt(~gt) if gt.any() else None
        probs = {}
        for seed, (folder, spec) in exports.items():
            path = folder / f"{image}.npy"
            assert sha(path) == spec["maps"][image]
            prob = probability(seed, image)
            assert prob.shape == gt.shape and prob.dtype == np.float32 and np.isfinite(prob).all()
            assert 0 <= prob.min() <= prob.max() <= 1
            probs[seed] = prob
        pred = {s: p >= np.float32(runs[s]["threshold"]) for s, p in probs.items()}
        recurrence = np.sum([p & ~gt for p in pred.values()], axis=0)
        repeat_fp.append(dict(image=image, group=item["group"], gt_pixels=int(gt.sum()),
                              **{f"fp_pixels_in_at_least_{k}_seeds": int((recurrence >= k).sum()) for k in (2, 5, 10)}))
        for seed, prediction in pred.items():
            t = runs[seed]["threshold"]
            errors = prediction & ~gt
            counts = dict(tp=int((prediction & gt).sum()), fp=int(errors.sum()),
                          fn=int((~prediction & gt).sum()), tn=int((~prediction & ~gt).sum()))
            for key, val in counts.items():
                totals[seed, key] += val
            base = dict(seed=seed, image=image, group=item["group"], threshold=t)
            stats = dict(gt_pixels=int(gt.sum()), predicted_pixels=int(prediction.sum()), fp_pixels=counts["fp"],
                         pixel_fpr=counts["fp"]/bg if bg else None,
                         fp_fraction_predicted=counts["fp"]/int(prediction.sum()) if prediction.any() else None)
            image_rows.append(dict(**base, **stats))
            labels, n = ndi.label(errors, structure=structure)
            areas = np.bincount(labels.ravel(), minlength=n+1)
            for idx, box in enumerate(ndi.find_objects(labels), 1):
                component = labels[box] == idx
                dist = distance[box][component] if distance is not None else None
                near = int((dist <= 5).sum()) if dist is not None else 0
                nearest = float(dist.min()) if dist is not None else None
                area = int(areas[idx])
                category = ("gt_empty" if dist is None else "detached" if nearest > 5
                            else "boundary" if near * 2 >= area else "mixed_boundary_detached")
                same = recurrence[box][component]
                fp.append(dict(**base, **stats, category=category, component=idx, area_px=area,
                               nearest_gt_px=nearest, within_5px_gt=near,
                               y0=box[0].start, y1=box[0].stop, x0=box[1].start, x1=box[1].stop,
                               repeated_at_least_5_seed_fraction=float((same >= 5).mean()),
                               peak_seed_count=int(same.max())))
            assert sum(areas[1:]) == counts["fp"]
            for r in regions[image]:
                area, rid = r["area"], r["id"]
                values = probs[seed].flat[pixels[r["key"]]]
                hits = int((values >= np.float32(t)).sum())
                assert len(values) == area and hits == lookup[seed][rid]["overlap_px"]
                bucket, material = size(area), r["label"]
                for key in ((bucket, "all"), ("all", material), (bucket, material)):
                    denominators[key] += 1
                if 2*hits >= area:
                    continue
                fn.append(dict(**base, region_id=rid, material=material, size=bucket, area_px=area,
                               overlap_pixels=hits, overlap_pct=100*hits/area,
                               category="complete" if not hits else "partial" if 10*hits < area else "incomplete",
                               max_probability=float(values.max()), p95_probability=float(np.percentile(values, 95))))
    for seed, result in results.items():
        for key in ("tp", "fp", "fn", "tn"):
            assert totals[seed, key] == result["metrics"][key]
    save("fn_candidates.csv", fn)
    save("fp_candidates.csv", fp)
    save("fp_per_image_seed.csv", image_rows)
    save("fp_recurrence_by_image.csv", repeat_fp)
    breakdown = Counter()
    repeated = defaultdict(Counter)
    for r in fn:
        for key in ((r["size"], "all"), ("all", r["material"]), (r["size"], r["material"])):
            breakdown[key, r["category"]] += 1
        repeated[r["region_id"]][r["category"]] += 1
    save("fn_by_size_material.csv", [dict(size=k[0], material=k[1], region_seed_pairs=n,
          **{c: breakdown[k, c] for c in ("complete", "partial", "incomplete")}) for k,n in sorted(denominators.items())])
    save("fn_recurrence.csv", [dict(region_id=rid, missed_seeds=v["complete"]+v["partial"],
         complete=v["complete"], partial=v["partial"], incomplete=v["incomplete"],
         missed_seed_ids=" ".join(str(r["seed"]) for r in fn if r["region_id"] == rid and r["category"] != "incomplete"))
         for rid,v in sorted(repeated.items(), key=lambda kv: (-kv[1]["complete"]-kv[1]["partial"], kv[0]))])
    save("failure_by_seed.csv", [dict(seed=s, **{c:sum(r["seed"] == s and r["category"] == c for r in fn)
         for c in ("complete","partial","incomplete")}, fp_pixels=totals[s,"fp"],
         fp_components=sum(r["seed"] == s for r in fp)) for s in sorted(runs)])

    # Select distinct targets and cover failure types using EF evidence only.
    fn_ranked = sorted(fn, key=lambda r: (-repeated[r["region_id"]]["complete"]-repeated[r["region_id"]]["partial"],
                   r["overlap_pct"], r["max_probability"], r["seed"]))
    fn_selected = []
    for category, bucket in (("complete","tiny"), ("complete","small"), ("partial","large"),
                             ("incomplete",None), ("complete",None)):
        eligible = [r for r in fn_ranked if r["category"] == category and (bucket is None or r["size"] == bucket)
                    and r["image"] not in {x["image"] for x in fn_selected}]
        if eligible:
            fn_selected.append(eligible[0])
    for r in fn_ranked:
        if len(fn_selected) < 5 and r["image"] not in {x["image"] for x in fn_selected}:
            fn_selected.append(r)
    fp_selected = []
    for category in ("gt_empty", "detached", "boundary", "mixed_boundary_detached", None, None):
        if len(fp_selected) == 5:
            break
        eligible = [r for r in fp if (category is None or r["category"] == category)
                    and r["image"] not in {x["image"] for x in fp_selected}]
        if eligible:
            fp_selected.append(max(eligible, key=lambda r: r["area_px"] *
                                   (r["repeated_at_least_5_seed_fraction"] if category is None else 1)))
    for kind, selected in (("fn", fn_selected), ("fp", fp_selected)):
        save(f"selected_{kind}.csv", [dict(panel=i, **r) for i,r in enumerate(selected, 1)])
        for i, row in enumerate(selected, 1):
            image, seed = row["image"], row["seed"]
            path = RGB / f"{image}.npz"
            assert sha(path) == exports[seed][1]["npz"][image]
            with np.load(path, allow_pickle=False) as data:
                packed = data["image"]
            assert packed.shape == (512, 768, 19)
            prob, gt = probability(seed, image), mask("g_" + image)
            if kind == "fn":
                target = mask(next(r["key"] for r in regions[image] if r["id"] == row["region_id"]))
            else:
                labels, _ = ndi.label((prob >= np.float32(row["threshold"])) & ~gt, structure=structure)
                target = labels == row["component"]
            assert target.sum() == row["area_px"]
            panels(row, i, kind, gt, target, prob, packed)
    print(Counter(r["category"] for r in fn), Counter(r["category"] for r in fp))


if __name__ == "__main__":
    main()
