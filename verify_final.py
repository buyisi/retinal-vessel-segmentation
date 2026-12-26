"""Check a B14 release on unlabelled DRIVE images. No accuracy estimates."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from drive_protocol import ROOT, THRESHOLD, binary, input_tensor, mask, restore
from evaluate_drive import make_model, _sha256_file
from evaluate_ensemble import probability
from train_baseline import B8_SIZE, EPOCHS, SEEDS


def plot_losses(histories, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    for seed, color in zip(SEEDS, ("#136e66", "#314c99", "#bb5b2a")):
        losses = histories[seed]
        ax.plot(range(1, EPOCHS + 1), losses, lw=1.6, color=color,
                label=f"Seed {seed}   /   {losses[-1]:.4f}")
    ax.set(xlabel="Epoch", ylabel="Training BCE", title="B14   /   20 DRIVE training images",
           xlim=(1, EPOCHS), ylim=(0, None))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(output / "training.png", dpi=160)
    plt.close(fig)


def load_members(run, device):
    cfg = json.loads((run / "protocol.json").read_text())
    members = json.loads((run / "members.json").read_text())
    if (cfg["training"] != list(range(21, 41)) or cfg["validation"] or cfg["epochs"] != EPOCHS
            or tuple(cfg["model_size"]) != B8_SIZE or cfg["threshold"] != THRESHOLD
            or tuple(m["seed"] for m in members) != SEEDS or len({m["sha256"] for m in members}) != 3):
        raise ValueError("Unexpected B14 protocol or ensemble")
    models, histories = {}, {}
    for member in members:
        seed = member["seed"]
        path = run / str(seed) / "final.pth"
        if path != run / member["weights"] or _sha256_file(path) != member["sha256"]:
            raise ValueError(f"Checkpoint mismatch: {seed}")
        with (path.parent / "history.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        losses = [float(row["train_bce"]) for row in rows]
        if ([int(row["epoch"]) for row in rows] != list(range(1, EPOCHS + 1))
                or not np.isfinite(losses).all()):
            raise ValueError(f"Incomplete training: {seed}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if not all(torch.isfinite(t).all() for t in state.values()):
            raise ValueError(f"Non-finite weights: {seed}")
        model = make_model(device)
        model.load_state_dict(state)
        models[seed] = model.eval()
        histories[seed] = losses
    return models, histories


@torch.inference_mode()
def main(run):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, histories = load_members(run, device)
    out = ROOT / "outputs/B14" / run.name
    out.mkdir(parents=True, exist_ok=True)
    plot_losses(histories, out)
    data = ROOT / "data/DRIVE/test"
    rows = []
    for i in range(1, 21):
        stem = f"{i:02d}_test"
        with Image.open(data / "images" / f"{stem}.tif") as image:
            x = input_tensor(image, B8_SIZE).unsqueeze(0).to(device)
            size = image.size
        valid = mask(data / "mask" / f"{stem}_mask.gif")
        if valid.shape != size[::-1] or not valid.any():
            raise ValueError(f"Invalid FOV: {stem}")
        maps = {str(s): probability([m], x) for s, m in models.items()}
        combined = probability(list(models.values()), x)
        torch.testing.assert_close(combined, torch.stack(list(maps.values())).mean(0))
        maps["ensemble"] = combined
        for tag, tensor in maps.items():
            prob = restore(tensor.cpu().numpy(), size)
            if (prob.shape != valid.shape or not np.isfinite(prob).all()
                    or prob.min() < 0 or prob.max() > 1):
                raise ValueError(f"Invalid probabilities: {stem}/{tag}")
            pred = binary(prob) & valid
            count = int(pred.sum())
            if count == 0 or count == valid.sum():
                raise ValueError(f"Degenerate prediction: {stem}/{tag}")
            folder = out / tag
            folder.mkdir(exist_ok=True)
            target = folder / f"{stem}_prediction.png"
            Image.fromarray(pred.astype(np.uint8) * 255).save(target)
            with Image.open(target) as saved:
                if not np.array_equal(np.asarray(saved), pred.astype(np.uint8) * 255):
                    raise ValueError(f"Output mismatch: {target}")
            rows.append(dict(image=stem, mode=tag, width=size[0], height=size[1],
                             vessel_pixels=count, fov_pixels=int(valid.sum())))
    with (out / "checks.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    report = dict(device=str(device), epochs=EPOCHS, predictions=len(rows),
                  training_bce={s: dict(first=v[0], final=v[-1]) for s, v in histories.items()},
                  note="Unlabelled inference checks only. No test accuracy or Dice.")
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
