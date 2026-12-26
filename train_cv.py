"""B12: paired five-fold DRIVE cross-validation, no outer-fold checkpoint selection."""
import argparse
import json
from datetime import datetime
from pathlib import Path

from train_baseline import (BATCH, B8_SIZE, EPOCHS, GEOMETRY, SEEDS, samples, train)
from drive_protocol import ROOT, SIZE, THRESHOLD, TRAIN, VALID, audit

import numpy as np
import torch
import monai

SIZES = {"B2": SIZE, "B11": B8_SIZE}


def protocol():
    ids = TRAIN + VALID
    held = np.random.default_rng(42).permutation(ids).reshape(5, 4)
    folds = [dict(train=sorted(set(ids) - set(group)), held=sorted(group.tolist())) for group in held]
    if (sorted(i for fold in folds for i in fold["held"]) != sorted(ids)
            or any(len(f["train"]) != 16 or set(f["train"]) & set(f["held"]) for f in folds)):
        raise ValueError("Invalid five-fold partition")
    return dict(folds=folds, split_seed=42, sizes=SIZES, seeds=SEEDS, geometry=GEOMETRY,
                epochs=EPOCHS, selection="fixed final epoch", threshold=THRESHOLD,
                batch=BATCH, loss="BCE full image", optimizer="Adam lr=0.001 wd=5e-5",
                torch=torch.__version__, monai=monai.__version__)


def jobs(cfg):
    for seed in cfg["seeds"]:
        for number, fold in enumerate(cfg["folds"], 1):
            for tag, size in cfg["sizes"].items():
                yield number, fold, seed, tag, tuple(size)


def main(resume=None):
    if audit() != json.loads((ROOT / "outputs/E01/split.json").read_text(encoding="utf8")):
        raise ValueError("Data changed since E01")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    cfg = dict(protocol(), device=str(device))
    out = resume or ROOT / "outputs/B12" / datetime.now().strftime("%Y%m%d-%H%M%S")
    manifest = out / "protocol.json"
    if resume:
        if json.loads(manifest.read_text()) != json.loads(json.dumps(cfg)):
            raise ValueError("Cannot resume a different protocol")
    else:
        out.mkdir(parents=True)
        manifest.write_text(json.dumps(cfg, indent=2))
    print(out, flush=True)
    for n, fold, seed, tag, size in jobs(cfg):
        folder = out / f"fold{n}" / str(seed) / tag
        if (folder / "final.pth").exists():
            continue
        folder.parent.mkdir(parents=True, exist_ok=True)
        print(f"fold={n} seed={seed} {tag}", flush=True)
        xs, ys = [torch.stack(t) for t in zip(*samples(fold["train"], device, True, size=size))]
        train(seed, folder, device, xs, ys, None, geometry=True, final_only=True)
        del xs, ys
    print("Completed all five folds", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", type=Path)
    main(parser.parse_args().resume)
