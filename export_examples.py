"""Offline replay of examples with frozen weights. Outputs remain local and Git-ignored."""

import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from drive_protocol import ROOT, DATA, input_tensor, mask, restore
from evaluate_drive import make_model, _sha256_file
from export_versions import DIRS, rows


@torch.inference_mode()
def forward(record, image, member):
    path = ROOT / member["file"]
    if _sha256_file(path) != member["sha256"]:
        raise ValueError(record["id"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tag = record["experiment"]
    model = make_model(device, attention=tag == "B9", multiscale=tag == "B10")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    x = input_tensor(image, (record["config"]["size"],) * 2).unsqueeze(0).to(device)
    return model.eval()(x).sigmoid()[0, 0].cpu().numpy()


def validate(r, key, pred, truth):
    if r["split"] == "holdout":
        source = ROOT / Path(r["sources"][0]).parent / "per_image_metrics.csv"
        row = next(
            item
            for item in rows(source)
            if item["image_id"] == "34" and float(item["threshold"]) == float(key)
        )
        expected = float(row["dice"])
    elif r["experiment"] == "B12":
        row = next(
            item
            for item in rows(DIRS[12] / "oof.csv")
            if item["image_id"] == "28"
            and item["seed"] == r["seed"]
            and item["model"] == r["id"].split("-")[1]
        )
        expected = float(row["dice"])
    else:
        row = next(item for item in rows(DIRS[13] / "images.csv") if item["image_id"] == "28")
        expected = float(row["ensemble_dice"])
    dice = 2 * (pred & truth).sum() / (pred.sum() + truth.sum())
    if abs(dice - expected) > 1e-7:
        raise ValueError((r["id"], key, dice, expected))
    return float(dice)


def run():
    records = json.loads((ROOT / "knowledge/versions.json").read_text(encoding="utf8"))
    target = ROOT / "outputs/B18_gallery"
    target.mkdir(exist_ok=True)
    stats = {}
    held = {}
    for uid, r in records.items():
        if r["experiment"] == "B14" or uid == "B13-single":
            continue
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(r["experiment"] not in ("B13", "B12", "V1.0"))
        name = r["example"]
        image = Image.open(DATA / f"images/{name}.tif").convert("RGB")
        valid = mask(DATA / f"mask/{name}_mask.gif")
        truth = mask(DATA / ("1st_manual/" + name[:2] + "_manual1.gif")) & valid
        if uid == "B13-ensemble":
            prob = np.stack([held[s] for s in ("42", "123", "2026")]).mean(axis=0)
        else:
            prob = forward(r, image, r["weights"][0])
            if uid.startswith("B12-B11"):
                held[r["seed"]] = prob
        array = restore(prob, image.size)
        for key in r["scores"]:
            pred = (array >= float(key)) & valid
            filename = f"{uid}_{key}.png"
            stats[filename] = validate(r, key, pred, truth)
            Image.fromarray(pred.astype("uint8") * 255).save(target / filename)
        print(uid, "verified", len(r["scores"]), flush=True)
    (target / "verified.json").write_text(json.dumps(stats, indent=2), encoding="utf8")


if __name__ == "__main__":
    run()
