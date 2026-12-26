"""Paired B1 minus B0 analysis at the preselected operating point."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def per_image(run, cfg):
    records = {}
    for seed in cfg["seeds"]:
        folder = run / str(seed)
        rows = read_csv(folder / "per_image_metrics.csv")
        for row in rows:
            if float(row["threshold"]) != cfg["threshold"]:
                continue
            key = seed, int(row["image_id"])
            if key in records:
                raise ValueError(f"Duplicate pair {key}")
            records[key] = row
    expected = {(s, i) for s in cfg["seeds"] for i in cfg["validation"]}
    if set(records) != expected:
        raise ValueError(f"Incomplete or unexpected image IDs in {run}")
    return records


def plot_comparison(baseline, candidate, cfg, by_image):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    chinese = any(f.name == "Microsoft YaHei" for f in font_manager.fontManager.ttflist)
    if chinese:
        plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    fig = plt.figure(figsize=(12, 7), layout="constrained")
    grid = fig.add_gridspec(2, len(cfg["seeds"]))
    for col, seed in enumerate(cfg["seeds"]):
        ax = fig.add_subplot(grid[0, col])
        for root, label, color in [(baseline, "B0", "#425b93"), (candidate, "B1", "#008578")]:
            history = read_csv(root / str(seed) / "history.csv")
            scores = [float(r["validation_macro_dice"]) for r in history]
            epoch = int(np.argmax(scores)) + 1
            ax.plot(range(1, len(scores) + 1), scores, color=color, lw=1.4,
                    label=f"{label}   {max(scores):.4f}")
            ax.scatter(epoch, max(scores), color=color, zorder=3)
        ax.set(title=f"Seed {seed}", xlabel="Epoch", ylabel="Dice", ylim=(0, 0.85))
        ax.legend(loc="lower right", frameon=False)
    ax = fig.add_subplot(grid[1, :])
    bars = ax.bar([str(i) for i in by_image], list(by_image.values()),
                  color=["#008578" if v >= 0 else "#bf4d31" for v in by_image.values()])
    ax.bar_label(bars, fmt="%+.4f", padding=3)
    ax.margins(y=0.25)
    ax.axhline(0, color="#364253", lw=1)
    ax.set_title("逐图 Dice 差值（B1 减 B0，三个种子取平均）" if chinese else "Mean Dice difference by image (B1 minus B0)")
    ax.set_xlabel("DRIVE ID")
    for ax in fig.axes:
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("视野内训练与全图训练对比   /   固定阈值 0.35" if chinese else "FOV vs full-image BCE | threshold 0.35", fontsize=16)
    fig.savefig(candidate / "comparison.png", dpi=160)
    plt.close(fig)


def main(baseline, candidate, plot=False):
    cfg, other = [json.loads((d / "protocol.json").read_text()) for d in (baseline, candidate)]
    if cfg.pop("loss") != "BCE full image" or other.pop("loss") != "BCE FOV" or cfg != other:
        raise ValueError("Expected matching B0 and B1 protocols except for loss")
    a, b = [per_image(d, cfg) for d in (baseline, candidate)]
    metrics = ("dice", "iou", "sensitivity", "precision", "specificity", "fp", "fn")
    rows = []
    for key in sorted(a):
        x, y = a[key], b[key]
        if (x["valid_pixels"] != y["valid_pixels"] or
                int(x["tp"]) + int(x["fn"]) != int(y["tp"]) + int(y["fn"])):
            raise ValueError(f"Different evaluation masks or labels at {key}")
        row = dict(seed=key[0], image_id=key[1], b0_dice=x["dice"], b1_dice=y["dice"])
        for metric in metrics:
            row["delta_" + metric] = float(y[metric]) - float(x[metric])
        rows.append(row)
    with (candidate / "paired.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    # Average repeated predictions first, then resample whole validation images.
    by_image = {i: float(np.mean([r["delta_dice"] for r in rows if r["image_id"] == i]))
                for i in cfg["validation"]}
    rng = np.random.default_rng(42)
    draws = rng.choice(list(by_image.values()), (10000, len(by_image))).mean(axis=1)
    result = dict(threshold=cfg["threshold"], dice_delta_by_image=by_image,
                  image_wins=sum(v > 0 for v in by_image.values()),
                  dice_interval=np.quantile(draws, [0.025, 0.975]).tolist())
    for m in metrics:
        for tag, data in (("b0", a), ("b1", b)):
            result[f"{tag}_{m}"] = float(np.mean([float(r[m]) for r in data.values()]))
        result["delta_" + m] = result["b1_" + m] - result["b0_" + m]
    output = json.dumps(result, indent=2)
    (candidate / "paired.json").write_text(output, encoding="utf8")
    print(output)
    if plot:
        plot_comparison(baseline, candidate, cfg, by_image)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    main(args.baseline, args.candidate, args.plot)
