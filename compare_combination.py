"""Paired 2x2 DRIVE comparison of geometry and input resolution."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from compare_fov import centerline_metrics, per_image, read_csv

TAGS = ("B0", "B2", "B8", "B11")


def plot(runs, cfg, deltas, means):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    zh = any(f.name == "Microsoft YaHei" for f in font_manager.fontManager.ttflist)
    if zh:
        plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    fig = plt.figure(figsize=(13, 7), layout="constrained")
    grid = fig.add_gridspec(2, 3)
    colors = ["#717984", "#2b5da9", "#cd7930", "#008578"]
    for col, seed in enumerate(cfg["seeds"]):
        ax = fig.add_subplot(grid[0, col])
        for tag, run, color in zip(TAGS, runs, colors):
            history = read_csv(run / str(seed) / "history.csv")
            y = [float(r["validation_macro_dice"]) for r in history]
            ax.plot(range(1, len(y) + 1), y, lw=1.3, label=tag, color=color)
        ax.set(title=f"Seed {seed}", xlabel="Epoch", ylabel="Dice", ylim=(0, 0.85))
        ax.legend(frameon=False, ncol=2, loc="lower right")
    ax = fig.add_subplot(grid[1, 0])
    bars = ax.bar(TAGS, means, color=colors)
    ax.bar_label(bars, fmt="%.4f", padding=3)
    ax.set(ylim=(0, 0.88), title="平均 Dice" if zh else "Mean Dice")
    ax = fig.add_subplot(grid[1, 1:])
    bars = ax.bar([str(i) for i in cfg["validation"]], deltas,
                  color=["#008578" if d >= 0 else "#bd4933" for d in deltas])
    ax.bar_label(bars, fmt="%+.4f", padding=3)
    ax.margins(y=0.25)
    ax.axhline(0, lw=1, color="#333333")
    ax.set(title="逐图 Dice 变化（B11 减 B2）" if zh else "Dice difference (B11 minus B2)", xlabel="DRIVE ID")
    for ax in fig.axes:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    fig.suptitle("B11   /   Geometry × Resolution   /   Dice @ 0.35", fontsize=16)
    fig.savefig(runs[-1] / "comparison.png", dpi=160)
    plt.close(fig)


def main(runs, with_plot=False, thin=False):
    configs = [json.loads((d / "protocol.json").read_text()) for d in runs]
    cfg = configs[0]
    geo = dict(horizontal_flip=0.5, degrees=15, padding="zeros")
    high = [592, 592]
    if (cfg["threshold"] != 0.35 or cfg["loss"] != "BCE full image"
            or set(cfg).intersection({"geometry", "model_size", "attention", "multiscale", "lighting", "scheduler"})
            or configs[1:] != [dict(cfg, geometry=geo), dict(cfg, model_size=high),
                               dict(cfg, geometry=geo, model_size=high)]):
        raise ValueError("Expected matching B0, B2, B8 and B11 runs in that order")
    out = runs[-1]
    data = [per_image(d, cfg) for d in runs]
    keys = [(s, i) for s in cfg["seeds"] for i in cfg["validation"]]
    shape = (len(cfg["seeds"]), len(cfg["validation"]))
    summary = {}
    for tag, run, protocol, records in zip(TAGS, runs, configs, data):
        metrics = ("dice", "iou", "precision", "sensitivity", "specificity", "fp", "fn")
        summary[tag] = {k: float(np.mean([float(r[k]) for r in records.values()])) for k in metrics}
        saved = json.loads((run / "results.json").read_text())
        if [r["seed"] for r in saved] != cfg["seeds"]:
            raise ValueError(f"Incomplete run: {tag}")
        for result in saved:
            seed = result["seed"]
            curve = [float(r["validation_macro_dice"]) for r in read_csv(run / str(seed) / "history.csv")]
            measured = np.mean([float(records[seed, i]["dice"]) for i in cfg["validation"]])
            if (len(curve) != cfg["epochs"] or np.argmax(curve) + 1 != result["epoch"]
                    or not np.isclose(max(curve), measured, atol=1e-8, rtol=0)):
                raise ValueError(f"Checkpoint or validation mismatch: {tag}, {seed}")
            report = json.loads((run / str(seed) / "evaluation_report.json").read_text(encoding="utf8"))
            if (report["model_size"] != protocol.get("model_size", [512, 512])
                    or report["fixed_threshold"] != cfg["threshold"]
                    or report.get("attention") or report.get("multiscale")):
                raise ValueError(f"Wrong evaluation settings: {tag}, {seed}")
    for key in keys:
        if len({(d[key]["valid_pixels"], int(d[key]["tp"]) + int(d[key]["fn"])) for d in data}) != 1:
            raise ValueError(f"Different masks at {key}")
    scores = np.array([[float(d[k]["dice"]) for k in keys] for d in data]).reshape(4, *shape)
    base, geometry, resolution, combined = scores
    effects = {"B11-B2": combined - geometry, "B11-B8": combined - resolution,
               "B11-B0": combined - base, "interaction": (combined - geometry) - (resolution - base)}
    draws = np.random.default_rng(42).integers(shape[1], size=(10000, shape[1]))
    paired = {}
    for name, effect in effects.items():
        by_image = effect.mean(axis=0)
        intervals = np.quantile(by_image[draws].mean(axis=1), [0.025, 0.975])
        paired[name] = dict(mean=float(effect.mean()), by_seed=dict(zip(cfg["seeds"], effect.mean(axis=1).tolist())),
                            wins=int((by_image > 0).sum()), interval=intervals.tolist())
    with (out / "paired.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "image_id", *TAGS, *effects])
        for j, key in enumerate(keys):
            writer.writerow([*key, *scores.reshape(4, -1)[:, j], *(v.flat[j] for v in effects.values())])
    result = dict(threshold=cfg["threshold"], metrics=summary, dice_effects=paired)
    if thin:
        groups = [(run, tag.lower(), protocol.get("model_size", [512, 512])[0])
                  for run, tag, protocol in zip(runs, TAGS, configs)]
        result["centerlines"] = centerline_metrics(groups, cfg, out, extended=True)
    output = json.dumps(result, indent=2)
    (out / "paired.json").write_text(output, encoding="utf8")
    print(output)
    if with_plot:
        plot(runs, cfg, effects["B11-B2"].mean(axis=0), scores.mean(axis=(1, 2)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs=4, help="B0 B2 B8 B11 directories in order")
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--thin", action="store_true")
    args = parser.parse_args()
    main(args.runs, args.plot, args.thin)
