"""B13: equal-weight probability ensemble of same-fold B11 checkpoints."""
import argparse
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

from evaluate_cv import METRICS, plot_results, score_map, write_csv
from train_cv import protocol
from train_baseline import samples
from drive_protocol import ROOT, THRESHOLD, audit, restore
from evaluate_drive import make_model, _sha256_file, _sync_if_cuda
from compare_fov import read_csv

import numpy as np
import torch


def probability(models, x):
    maps = [model(x).sigmoid()[0, 0] for model in models]
    return maps[0] if len(maps) == 1 else torch.stack(maps).mean(dim=0)


def benchmark(models, x, index):
    """Alternate timed forward passes on the same preloaded input, excluding CPU postprocessing."""
    groups = {"single_ms": [models[index % len(models)]], "ensemble_ms": models}
    times = {k: [] for k in groups}
    for trial in range(6):
        for key in list(groups)[::1 if (trial + index) % 2 else -1]:
            _sync_if_cuda(x.device)
            start = perf_counter()
            probability(groups[key], x)
            _sync_if_cuda(x.device)
            times[key].append(1000 * (perf_counter() - start))
    return {k: float(np.median(v)) for k, v in times.items()}


@torch.inference_mode()
def evaluate(source, cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = [r for r in read_csv(source / "oof.csv") if r["model"] == "B11"]
    refs = {(int(r["fold"]), int(r["seed"]), int(r["image_id"])): r for r in saved}
    expected = {(n, s, i) for n, fold in enumerate(cfg["folds"], 1)
                for s in cfg["seeds"] for i in fold["held"]}
    if len(saved) != len(expected) or set(refs) != expected:
        raise ValueError("Missing or duplicate B12 held-out predictions")
    models = [make_model(device).eval() for _ in cfg["seeds"]]
    rows, hashes = [], {}
    torch.backends.cudnn.benchmark = False
    for n, fold in enumerate(cfg["folds"], 1):
        held = fold["held"]
        for seed, model in zip(cfg["seeds"], models):
            path = source / f"fold{n}" / str(seed) / "B11" / "final.pth"
            digest = _sha256_file(path)
            if any(refs[n, seed, i]["weights_sha256"] != digest for i in held):
                raise ValueError(f"Wrong B11 weights for fold {n}, seed {seed}")
            hashes[str(path.relative_to(source))] = digest
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        data = samples(held, device, False, size=tuple(cfg["sizes"]["B11"]))
        for i, (x, y, valid) in zip(held, data, strict=True):
            row = dict(image_id=i, fold=n, threshold=THRESHOLD)
            members, maps = [], []
            for seed, model in zip(cfg["seeds"], models):
                ref = refs[n, seed, i]
                p = probability([model], x)
                maps.append(p)
                metrics = score_map(restore(p.cpu().numpy(), y.shape[::-1]), y, valid)
                # AP depends on ranking near-tied float probabilities. Require exact pixel counts.
                row[f"seed_{seed}_ap_error"] = abs(metrics["ap"] - float(ref["ap"]))
                mismatch = {k: (v, float(ref[k])) for k, v in metrics.items()
                            if not np.isclose(v, float(ref[k]), atol=1e-6 if k == "ap" else 1e-12, rtol=0)}
                if float(ref["threshold"]) != THRESHOLD or mismatch:
                    raise ValueError(f"B12 mismatch for {n}, {seed}, {i}: {mismatch}")
                row[f"seed_{seed}_dice"] = metrics["dice"]
                members.append(metrics)
            # Average float sigmoid probabilities before resizing and thresholding.
            mean_map = torch.stack(maps).mean(dim=0)
            ensemble = score_map(restore(mean_map.cpu().numpy(), y.shape[::-1]), y, valid)
            for k in METRICS:
                row["single_" + k] = float(np.mean([m[k] for m in members]))
                row["ensemble_" + k] = ensemble[k]
                row["delta_" + k] = ensemble[k] - row["single_" + k]
            row.update(benchmark(models, x, len(rows)))
            rows.append(row)
    return sorted(rows, key=lambda r: r["image_id"]), hashes, str(device)


def average(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k not in ("image_id", "fold", "threshold")}


def main(source):
    cfg = json.loads((source / "protocol.json").read_text())
    if cfg != json.loads(json.dumps(dict(protocol(), device=cfg["device"]))):
        raise ValueError("Unexpected fold assignment or B12 settings")
    if audit() != json.loads((ROOT / "outputs/E01/split.json").read_text(encoding="utf8")):
        raise ValueError("DRIVE data changed")
    rows, hashes, device = evaluate(source, cfg)
    folds = [dict(fold=n, **average([r for r in rows if r["fold"] == n])) for n in range(1, 6)]
    summary = dict(overall=average(rows), threshold=THRESHOLD, images_won=sum(r["delta_dice"] > 0 for r in rows),
                   folds_won=sum(f["delta_dice"] > 0 for f in folds))
    for tag in ["single", "ensemble", *[f"seed_{s}" for s in cfg["seeds"]]]:
        summary[tag + "_fold_sd"] = float(np.std([f[tag + "_dice"] for f in folds], ddof=1))
    out = ROOT / "outputs/B13" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    manifest = dict(source=source.name, b12=cfg, weights=hashes, device=device,
                    method="mean of three sigmoid maps, restore, fixed threshold")
    (out / "protocol.json").write_text(json.dumps(manifest, indent=2))
    write_csv(out / "images.csv", rows)
    write_csv(out / "folds.csv", folds)
    result = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(result)
    print(out, result, flush=True)
    plot_results(out, folds, rows, tags=("single", "ensemble"), experiment="B13")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Completed B12 directory")
    main(parser.parse_args().source)
