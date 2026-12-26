"""Summarize a completed B0 through B11 run against frozen V1.0, without retuning."""
import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from drive_protocol import ROOT, SIZE, THRESHOLD, VALID, restore
from evaluate_drive import make_model, _sha256_file
from train_baseline import samples


@torch.inference_mode()
def diagnostic(model, data):
    aps, bands = [], []
    for x, y, valid in data:
        probability = restore(model(x).sigmoid()[0, 0].cpu().numpy(), y.shape[::-1])
        aps.append(average_precision_score(y[valid], probability[valid]))
        vessel = probability[valid & y]
        bands.append(np.mean((vessel >= THRESHOLD) & (vessel < 0.40)))
    return statistics.mean(aps), statistics.mean(bands)


def main(run):
    cfg = json.loads((run / "protocol.json").read_text())
    results = json.loads((run / "results.json").read_text())
    if [r["seed"] for r in results] != cfg["seeds"] or cfg["threshold"] != THRESHOLD:
        raise ValueError("Incomplete run or threshold mismatch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_by_size = {}
    old = ROOT / "models/baselines/V1.0/best_metric_model_segmentation2d_dict.pth"
    paths = [("V1.0", ROOT / "outputs/E04", old)]
    paths += [(str(r["seed"]), run / str(r["seed"]), run / str(r["seed"]) / "best.pth")
              for r in results]
    table = []
    for name, folder, weights in paths:
        metadata = json.loads((folder / "evaluation_report.json").read_text(encoding="utf8"))
        if metadata["weights_sha256"] != _sha256_file(weights) or metadata["fixed_threshold"] != THRESHOLD:
            raise ValueError(f"Report mismatch: {name}")
        attention = name != "V1.0" and cfg.get("attention", False)
        multiscale = name != "V1.0" and cfg.get("multiscale", False)
        if (metadata.get("attention", False) != attention
                or metadata.get("multiscale", False) != multiscale):
            raise ValueError(f"Architecture mismatch: {name}")
        model = make_model(device, attention=attention, multiscale=multiscale)
        model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        model.eval()
        size = SIZE if name == "V1.0" else tuple(cfg.get("model_size", SIZE))
        if tuple(metadata["model_size"]) != size:
            raise ValueError(f"Evaluation size mismatch: {name}")
        if size not in data_by_size:
            data_by_size[size] = list(samples(VALID, device, False, size=size))
        ap, band = diagnostic(model, data_by_size[size])
        with (folder / "threshold_summary.csv").open(encoding="utf-8-sig") as f:
            row = next(r for r in csv.DictReader(f) if float(r["threshold"]) == THRESHOLD)
        metrics = {k: float(row["macro_" + k]) for k in ("dice", "iou", "sensitivity", "precision", "specificity")}
        table.append(dict(model=name, **metrics, AP=ap, vessel_band=band))
    for label, fn in [("mean", statistics.mean), ("sample_sd", statistics.stdev)]:
        table.append(dict(model=label, **{k: fn(r[k] for r in table[1:4])
                                          for k in table[0] if k != "model"}))
    with (run / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        print(row["model"], *(round(v, 5) for k, v in row.items() if k != "model"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
