"""Evaluate fixed final B12 checkpoints solely on their held-out DRIVE images."""
import argparse
import csv
import json
from pathlib import Path

from train_cv import jobs, protocol
from train_baseline import samples
from drive_protocol import ROOT, THRESHOLD, audit, binary, restore
from evaluate_drive import make_model, _counts, _metrics_from_counts, _sha256_file
from compare_fov import extra_fragments_per_1000, read_csv

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize
from sklearn.metrics import average_precision_score

METRICS = ("dice", "iou", "precision", "sensitivity", "specificity", "ap", "fp", "fn",
           "thin_recall", "thick_recall", "fragments_per_1000")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def evaluate(run, cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model(device).eval()
    rows = []
    for n, fold, seed, tag, size in jobs(cfg):
        folder = run / f"fold{n}" / str(seed) / tag
        weights = folder / "final.pth"
        history = read_csv(folder / "history.csv")
        if ([int(r["epoch"]) for r in history] != list(range(1, cfg["epochs"] + 1))
                or not all(np.isfinite(float(r["train_bce"])) for r in history)):
            raise ValueError(f"Incomplete training in {folder}")
        model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        digest = _sha256_file(weights)
        held = fold["held"]
        for i, (x, y, valid) in zip(held, samples(held, device, False, size=size), strict=True):
            prob = restore(model(x).sigmoid()[0, 0].cpu().numpy(), y.shape[::-1])
            pred = binary(prob)
            counts = _counts(pred, y, valid)
            center = skeletonize(y) & valid
            thin = center & (distance_transform_edt(y) <= 2)
            thick = center & ~thin
            if not thin.any() or not thick.any():
                raise ValueError(f"Missing centerline class on image {i}")
            rows.append(dict(fold=n, seed=seed, model=tag, image_id=i, threshold=THRESHOLD,
                             **counts, **_metrics_from_counts(counts),
                             ap=float(average_precision_score(y[valid], prob[valid])),
                             thin_recall=float(pred[thin].mean()), thick_recall=float(pred[thick].mean()),
                             fragments_per_1000=extra_fragments_per_1000(center, pred),
                             weights_sha256=digest))
    return rows


def summarize(rows, cfg):
    lookup = {(r["image_id"], r["seed"], r["model"]): r for r in rows}
    expected = {(i, seed, tag) for _, fold, seed, tag, _ in jobs(cfg) for i in fold["held"]}
    if len(rows) != len(expected) or set(lookup) != expected:
        raise ValueError("Incomplete or duplicated out-of-fold results")
    for n, fold, seed, tag, _ in jobs(cfg):
        for i in fold["held"]:
            r = lookup[i, seed, tag]
            ref = lookup[i, cfg["seeds"][0], "B2"]
            if (r["fold"] != n or i in fold["train"] or r["threshold"] != cfg["threshold"]
                    or r["valid_pixels"] != ref["valid_pixels"] or r["tp"] + r["fn"] != ref["tp"] + ref["fn"]):
                raise ValueError(f"Unmatched fold, mask, or threshold: {n}, {i}")

    def pair(subset):
        result = {}
        for metric in METRICS:
            for tag in ("B2", "B11"):
                result[tag + "_" + metric] = float(np.mean([r[metric] for r in subset if r["model"] == tag]))
            result["delta_" + metric] = result["B11_" + metric] - result["B2_" + metric]
        return result

    def grouped(key):
        return [{key: v, **pair([r for r in rows if r[key] == v])} for v in sorted({r[key] for r in rows})]

    images, folds, seeds = [grouped(k) for k in ("image_id", "fold", "seed")]
    by_run = [dict(fold=n, seed=s, **pair([r for r in rows if r["fold"] == n and r["seed"] == s]))
              for n in range(1, 6) for s in cfg["seeds"]]
    summary = dict(overall=pair(rows), threshold=cfg["threshold"], predictions=len(rows))
    for name, group in (("images", images), ("folds", folds), ("seeds", seeds), ("pairs", by_run)):
        summary[name + "_won"] = sum(r["delta_dice"] > 0 for r in group)
    for tag in ("B2", "B11"):
        summary[tag + "_fold_sd"] = float(np.std([r[tag + "_dice"] for r in folds], ddof=1))
    return summary, images, folds, seeds, by_run


def plot_results(run, folds, images):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(12, 7), layout="constrained")
    for tag, color, offset in [("B2", "#385990", -0.18), ("B11", "#007d6e", 0.18)]:
        values = [r[tag + "_dice"] for r in folds]
        bars = ax.bar(np.arange(1, 6) + offset, values, width=0.35, color=color, label=tag)
        ax.bar_label(bars, fmt="%.4f", padding=3)
    ax.set(xticks=range(1, 6), xlabel="Held-out fold", ylabel="Mean Dice", ylim=(0, 1))
    ax.legend(ncol=2, frameon=False)
    deltas = [100 * r["delta_dice"] for r in images]
    bars = bx.bar([str(r["image_id"]) for r in images], deltas,
                  color=["#007d6e" if v >= 0 else "#bc4832" for v in deltas])
    bx.bar_label(bars, fmt="%+.2f", fontsize=8, padding=3)
    bx.axhline(0, color="#324253", lw=1)
    bx.margins(y=0.22)
    bx.set(xlabel="DRIVE image ID", ylabel="Dice difference (percentage points)",
           title="B11 minus B2 on each held-out image, averaged across 3 seeds")
    for axis in (ax, bx):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.18)
    fig.suptitle("B12   /   Five-fold cross-validation   /   Dice @ 0.35", fontsize=16)
    fig.savefig(run / "comparison.png", dpi=160)
    plt.close(fig)


def main(run):
    cfg = json.loads((run / "protocol.json").read_text())
    if cfg != json.loads(json.dumps(dict(protocol(), device=cfg["device"]))):
        raise ValueError("Unexpected B12 configuration")
    if audit() != json.loads((ROOT / "outputs/E01/split.json").read_text(encoding="utf8")):
        raise ValueError("DRIVE data changed")
    rows = evaluate(run, cfg)
    summary, images, folds, seeds, by_run = summarize(rows, cfg)
    for name, data in [("oof", rows), ("images", images), ("folds", folds), ("seeds", seeds),
                       ("fold_seed", by_run)]:
        write_csv(run / (name + ".csv"), data)
    output = json.dumps(summary, indent=2, allow_nan=False)
    (run / "summary.json").write_text(output)
    print(output)
    plot_results(run, folds, images)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
