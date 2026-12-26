"""Paired B1 through B10 minus B0 analysis at the preselected operating point."""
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


def plot_comparison(baseline, candidate, cfg, by_image, variant):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    chinese = any(f.name == "Microsoft YaHei" for f in font_manager.fontManager.ttflist)
    if chinese:
        plt.rcParams["font.family"] = "Microsoft YaHei"
    plt.rcParams["axes.unicode_minus"] = False
    scheduled = variant in ("B6", "B7")
    fig = plt.figure(figsize=(12, 9 if scheduled else 7), layout="constrained")
    grid = fig.add_gridspec(3 if scheduled else 2, len(cfg["seeds"]))
    if scheduled:
        ax = fig.add_subplot(grid[2, :])
        history = read_csv(candidate / str(cfg["seeds"][0]) / "history.csv")
        ax.axhline(0.001, ls="--", color="#425b93", label="B0")
        ax.plot([int(r["epoch"]) for r in history], [float(r["learning_rate"]) for r in history],
                color="#008578", label=variant)
        ax.set(xlabel="Epoch", ylabel="Learning rate", xlim=(1, cfg["epochs"]))
        ax.legend(frameon=False)
    for col, seed in enumerate(cfg["seeds"]):
        ax = fig.add_subplot(grid[0, col])
        for root, label, color in [(baseline, "B0", "#425b93"), (candidate, variant, "#008578")]:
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
    ax.set_title(f"逐图 Dice 差值（{variant} 减 B0，三个种子取平均）" if chinese else f"Mean Dice difference by image ({variant} minus B0)")
    ax.set_xlabel("DRIVE ID")
    for ax in fig.axes:
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    title = {"B1": "视野内训练", "B2": "几何增强", "B3": "亮度与对比度增强", "B4": "BCE + Soft Dice", "B5": "Tversky (FP 0.6 / FN 0.4)",
             "B6": "余弦退火学习率", "B7": "延迟余弦退火学习率", "B8": "输入分辨率 592 × 592",
             "B9": "注意力门 U-Net", "B10": "多尺度特征融合"}[variant] if chinese else variant
    fig.suptitle(f"{title} vs B0   /   Dice @ {cfg['threshold']:.2f}", fontsize=16)
    fig.savefig(candidate / "comparison.png", dpi=160)
    plt.close(fig)


def extra_fragments_per_1000(centerline, prediction):
    """Extra pieces of coverage per 1000 reference points, ignoring fully missed components."""
    from scipy.ndimage import label
    neighbors = np.ones((3, 3), dtype=bool)
    reference, _ = label(centerline, structure=neighbors)
    covered = centerline & prediction
    _, pieces = label(covered, structure=neighbors)
    touched = np.unique(reference[covered]).size
    return 1000.0 * (pieces - touched) / centerline.sum()


def thin_centerlines(baseline, candidate, cfg, variant):
    side = 592 if variant == "B8" else 512
    groups = [(baseline, "b0", 512), (candidate, variant.lower(), side)]
    return centerline_metrics(groups, cfg, candidate, extended=variant == "B10")


def centerline_metrics(groups, cfg, output_dir, extended=False):
    """Measure each run against the same native DRIVE reference skeletons."""
    import torch
    from scipy.ndimage import distance_transform_edt
    from skimage.morphology import skeletonize
    from drive_protocol import VALID, THRESHOLD, binary, restore
    from evaluate_drive import make_model, _sha256_file
    from train_baseline import samples

    if list(VALID) != cfg["validation"] or THRESHOLD != cfg["threshold"]:
        raise ValueError("Validation protocol changed")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = {}
    with torch.inference_mode():
        for run, tag, side in groups:
            model = make_model(device, attention=tag == "b9", multiscale=tag == "b10").eval()
            data = []
            for image_id, (x, y, valid) in zip(VALID, samples(VALID, device, False, size=(side, side))):
                centerline = skeletonize(y) & valid
                thin = centerline & (distance_transform_edt(y) <= 2)
                if not thin.any():
                    raise ValueError(f"No thin centerline for image {image_id}")
                data.append((image_id, x, centerline, thin))
            for seed in cfg["seeds"]:
                folder = run / str(seed)
                report = json.loads((folder / "evaluation_report.json").read_text(encoding="utf8"))
                weights = folder / "best.pth"
                if _sha256_file(weights) != report["weights_sha256"]:
                    raise ValueError(f"Weight mismatch in {folder}")
                model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
                for image_id, x, centerline, thin in data:
                    prob = model(x).sigmoid()[0, 0].cpu().numpy()
                    pred = binary(restore(prob, thin.shape[::-1]))
                    row = records.setdefault((seed, image_id), dict(
                        seed=seed, image_id=image_id, thin_pixels=int(thin.sum())))
                    row[tag + "_recall"] = float(pred[thin].mean())
                    if extended:
                        thick = centerline & ~thin
                        if not thick.any():
                            raise ValueError(f"No wider centerline for image {image_id}")
                        row[tag + "_thick_recall"] = float(pred[thick].mean())
                        row[tag + "_fragments_per_1000"] = extra_fragments_per_1000(centerline, pred)
    rows = list(records.values())
    with (output_dir / "thin_centerlines.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return {key: float(np.mean([r[key] for r in rows])) for key in rows[0]
            if key.startswith(tuple(tag + "_" for _, tag, _ in groups))}


def main(baseline, candidate, plot=False, thin=False):
    cfg, other = [json.loads((d / "protocol.json").read_text()) for d in (baseline, candidate)]
    if (cfg.get("loss") != "BCE full image" or "geometry" in cfg or "lighting" in cfg
            or "scheduler" in cfg or cfg.get("attention") or cfg.get("multiscale")
            or cfg.get("model_size", [512, 512]) != [512, 512]):
        raise ValueError("Expected B0 as the first run")
    if other == dict(cfg, loss="BCE FOV"):
        variant = "B1"
    elif other == dict(cfg, geometry=dict(horizontal_flip=0.5, degrees=15, padding="zeros")):
        variant = "B2"
    elif other == dict(cfg, lighting=dict(
            probability=0.5, brightness=[0.9, 1.1], contrast=[0.9, 1.1],
            center="per-channel spatial mean", order="contrast then brightness")):
        variant = "B3"
    elif other == dict(cfg, loss=dict(bce_weight=0.5, dice_weight=0.5, smooth=1e-6,
                                     scope="full image, per-image soft Dice")):
        variant = "B4"
    elif other == dict(cfg, loss=dict(alpha_fp=0.6, beta_fn=0.4, smooth=1e-6,
                                     scope="full image, per-image Tversky")):
        variant = "B5"
    elif other == dict(cfg, scheduler=dict(name="CosineAnnealingLR", T_max=cfg["epochs"] - 1,
                                          eta_min=1e-5, step="epoch")):
        variant = "B6"
    elif other == dict(cfg, scheduler=dict(name="CosineAnnealingLR", hold_epochs=150,
                                          T_max=50, eta_min=1e-4, step="epoch")):
        variant = "B7"
    elif other == dict(cfg, model_size=[592, 592]):
        variant = "B8"
    elif other == dict(cfg, attention=True):
        variant = "B9"
    elif other == dict(cfg, multiscale=True):
        variant = "B10"
    else:
        raise ValueError("Expected B1 through B10 with all other settings matching B0")
    if variant in ("B8", "B9", "B10"):
        for run, protocol in ((baseline, cfg), (candidate, other)):
            for seed in cfg["seeds"]:
                report = json.loads((run / str(seed) / "evaluation_report.json").read_text(encoding="utf8"))
                if (report["model_size"] != protocol.get("model_size", [512, 512])
                        or report.get("attention", False) != protocol.get("attention", False)
                        or report.get("multiscale", False) != protocol.get("multiscale", False)
                        or report["fixed_threshold"] != cfg["threshold"]):
                    raise ValueError(f"Evaluation protocol mismatch in {run} for seed {seed}")
    if variant in ("B6", "B7"):
        schedule = other["scheduler"]
        epochs = np.arange(1, cfg["epochs"] + 1)
        start = schedule.get("hold_epochs", 1)
        progress = np.maximum(epochs - start, 0) / schedule["T_max"]
        minimum = schedule["eta_min"]
        expected = minimum + (0.001 - minimum) * (1 + np.cos(np.pi * progress)) / 2
        for seed in cfg["seeds"]:
            history = read_csv(candidate / str(seed) / "history.csv")
            if ([int(r["epoch"]) for r in history] != list(epochs) or
                    not np.allclose([float(r["learning_rate"]) for r in history], expected,
                                    rtol=1e-9, atol=1e-12)):
                raise ValueError(f"Unexpected learning rate schedule for seed {seed}")
            if variant == "B7":
                original = read_csv(baseline / str(seed) / "history.csv")
                keys = ("epoch", "train_bce", "validation_macro_dice")
                if len(original) < start or any(
                        row[k] != ref[k] for row, ref in zip(history[:start], original) for k in keys):
                    raise ValueError(f"B7 differs from B0 during the fixed-rate phase for seed {seed}")
    tag_b = variant.lower()
    a, b = [per_image(d, cfg) for d in (baseline, candidate)]
    metrics = ("dice", "iou", "sensitivity", "precision", "specificity", "fp", "fn")
    rows = []
    for key in sorted(a):
        x, y = a[key], b[key]
        if (x["valid_pixels"] != y["valid_pixels"] or
                int(x["tp"]) + int(x["fn"]) != int(y["tp"]) + int(y["fn"])):
            raise ValueError(f"Different evaluation masks or labels at {key}")
        row = dict(seed=key[0], image_id=key[1], b0_dice=x["dice"])
        row[tag_b + "_dice"] = y["dice"]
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
    result = dict(candidate=variant, threshold=cfg["threshold"], dice_delta_by_image=by_image,
                  image_wins=sum(v > 0 for v in by_image.values()),
                  dice_interval=np.quantile(draws, [0.025, 0.975]).tolist())
    for m in metrics:
        for tag, data in (("b0", a), (tag_b, b)):
            result[f"{tag}_{m}"] = float(np.mean([float(r[m]) for r in data.values()]))
        result["delta_" + m] = result[tag_b + "_" + m] - result["b0_" + m]
    if thin:
        if variant not in ("B8", "B9", "B10"):
            raise ValueError("--thin is specific to B8 through B10")
        result["thin_centerlines"] = thin_centerlines(baseline, candidate, cfg, variant)
    output = json.dumps(result, indent=2)
    (candidate / "paired.json").write_text(output, encoding="utf8")
    print(output)
    if plot:
        plot_comparison(baseline, candidate, cfg, by_image, variant)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--thin", action="store_true", help="B8/B9/B10: measure thin centerline recall")
    args = parser.parse_args()
    main(args.baseline, args.candidate, args.plot, args.thin)
