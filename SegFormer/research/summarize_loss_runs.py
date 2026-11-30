"""Join epoch logs to existing Common Evaluator results without choosing a checkpoint."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from build_train_weight_maps import digest

METRICS = ("region_recall", "auspro", "spro", "iou", "pixel_recall", "pixel_precision", "pixel_fpr")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, records):
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def evaluate_rows(folder, checkpoint_hash):
    result = load_json(folder / "evaluation_summary.json")
    manifest = load_json(folder / "evaluation_manifest.json")
    if (result["protocol"] != "ucfw-common-v0.1-provisional" or result["provisional"] is not True
            or result["images"] != 84 or result["pixel_fpr"] > .02 or manifest["asset"]["split"] != "val"
            or manifest["input_metadata"].get("weights_sha256") != checkpoint_hash):
        raise ValueError(f"Evaluation does not match the checkpoint or Validation protocol: {folder}")
    rows = load_csv(folder / "per_region_metrics.csv")
    if len(rows) != 242 or len({r["id"] for r in rows}) != 242:
        raise ValueError(f"Incomplete Validation Region IDs: {folder}")
    breakdown = []
    for dimension, buckets in (
        ("size", {k: [r for r in rows if lo <= int(r["area"]) < hi] for k,lo,hi in (
            ("<1000",0,1000),("1000-<5000",1000,5000),("5000-<10000",5000,10000),
            (">=10000",10000,float("inf")),("<5000",0,5000))}),
        ("material", {label:[r for r in rows if r["label"] == label] for label in sorted({r["label"] for r in rows})}),
    ):
        for name, subset in buckets.items():
            detected = Counter(r["detected"] for r in subset)
            if set(detected) - {"True","False"}:
                raise ValueError("Invalid detection values")
            breakdown.append(dict(dimension=dimension, category=name, detected=detected["True"], regions=len(subset),
                                  recall=detected["True"]/len(subset) if subset else None))
    small = {r["category"]:r for r in breakdown if r["dimension"] == "size"}
    metrics = dict(available=True, **{k:result[k] for k in METRICS}, selected_threshold=result["selected_threshold"],
                   small_recall=small["<5000"]["recall"], tiny_recall=small["<1000"]["recall"],
                   group_b_false_alarm_image_fraction=result["group_b_false_alarm_image_fraction"])
    identity = (manifest["protocol_sha256"], manifest["asset"]["split_sha256"],
                manifest["asset"]["region_manifest_sha256"], manifest["asset"]["pixel_archive_sha256"],
                manifest["evaluator"]["source_sha256"])
    return metrics, breakdown, identity


def summarize(args):
    epochs, strata, controls = [], [], None
    evaluation_identity = None
    seen = set()
    for run in args.run:
        cfg = load_json(run / "run_config.json")
        name = cfg["experiment"]
        current = (cfg["controls"], cfg["initial_state"]["files"], cfg["split_sha256_lf"], cfg["data_sha256"], cfg["epochs"],
                   cfg["python"], cfg["torch"], cfg["cuda"], cfg["transformers"], cfg["gpu"])
        if (controls is not None and controls != current) or name in seen:
            raise ValueError("Runs differ in controlled settings or repeat an experiment ID")
        controls = current
        seen.add(name)
        history = load_csv(run / "epochs.csv")
        if [int(row["epoch"]) for row in history] != list(range(1, len(history)+1)):
            raise ValueError(f"Nonconsecutive epoch logs: {name}")
        for row in history:
            epoch = int(row["epoch"])
            if digest(run / row["checkpoint"] / "model.safetensors") != row["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint hash mismatch: {name} epoch {epoch}")
            folder = run / "validation" / f"epoch_{epoch:03d}"
            default = dict.fromkeys((*METRICS, "selected_threshold", "small_recall", "tiny_recall",
                                     "group_b_false_alarm_image_fraction"))
            data = dict(available=False, **default)
            if folder.exists():
                data, details, provenance = evaluate_rows(folder, row["checkpoint_sha256"])
                if evaluation_identity is not None and provenance != evaluation_identity:
                    raise ValueError("Common Evaluator provenance differs across results")
                evaluation_identity = provenance
                strata.extend(dict(experiment=name, epoch=epoch, **x) for x in details)
            epochs.append(dict(experiment=name, **row, **data))
    if not epochs:
        raise ValueError("No completed epoch records")
    args.out.mkdir(parents=True, exist_ok=False)
    save_csv(args.out / "epochs_comparison.csv", epochs)
    if strata:
        save_csv(args.out / "size_material_metrics.csv", strata)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for column in ("train_loss", "val_loss", "small_recall"):
        fig, ax = plt.subplots()
        for model in sorted(seen):
            values = [(int(r["epoch"]), float(r[column])) for r in epochs
                      if r["experiment"] == model and r[column] not in ("", None)]
            if values:
                ax.plot(*zip(*values), marker="o", label=model)
        if ax.lines:
            ax.legend()
            ax.set(xlabel="Epoch", ylabel=column.replace("_", " "))
            ax.grid(alpha=.25)
            fig.savefig(args.out / f"{column}.png", dpi=175, bbox_inches="tight")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    summarize(parser.parse_args())
