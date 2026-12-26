"""Train B0 or B1 from scratch. Historical train.py stays separate."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import csv
import json
import random
from datetime import datetime

import numpy as np
import torch
import monai
from PIL import Image
from drive_protocol import (ROOT, TRAIN, VALID, SIZE, THRESHOLD, audit, binary,
                            input_tensor, mask, pairs, restore)
from evaluate_drive import make_model, evaluate_model, _counts, _metrics_from_counts

SEEDS = (42, 123, 2026)
EPOCHS = 200
BATCH = 4


def training_mask(path, device):
    with Image.open(path) as im:
        pixels = np.asarray(im.convert("L").resize(SIZE, Image.Resampling.NEAREST)) >= 128
    return torch.tensor(pixels, dtype=torch.float32, device=device)


def samples(ids, device, training, fov_only=False):
    for _, path, label, fov in pairs(ids):
        with Image.open(path) as im:
            x = input_tensor(im).to(device)
        if training:
            sample = (x, training_mask(label, device))
            if fov_only:
                sample += (training_mask(fov, device),)
            yield sample
        else:
            yield x.unsqueeze(0), mask(label), mask(fov)


@torch.inference_mode()
def validation(model, validation_set):
    model.eval()
    scores = []
    for x, y, valid in validation_set:
        prob = model(x).sigmoid()[0, 0].cpu().numpy()
        pred = binary(restore(prob, y.shape[::-1]))
        scores.append(_metrics_from_counts(_counts(pred, y, valid))["dice"])
    return float(np.mean(scores))


def train(seed, out, device, xs, ys, validation_set, fovs=None):
    out.mkdir()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    model = make_model(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-5)
    best = -1
    weights = out / "best.pth"
    with (out / "history.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_bce", "validation_macro_dice"])
        for epoch in range(1, EPOCHS + 1):
            model.train()
            total = 0
            for idx in torch.randperm(len(xs), generator=order).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                logits = model(xs[idx]).squeeze(1)
                bce = torch.nn.functional.binary_cross_entropy_with_logits
                if fovs is None:
                    loss = bce(logits, ys[idx])
                else:
                    # Normalize by the number of in-field pixels in this batch.
                    valid = fovs[idx]
                    loss = (bce(logits, ys[idx], reduction="none") * valid).sum() / valid.sum()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(idx)
            score = validation(model, validation_set)
            log.writerow([epoch, total / len(xs), score])
            f.flush()
            if score > best:
                best, best_epoch = score, epoch
                torch.save(model.state_dict(), weights)
            if epoch % 25 == 0 or epoch == 1:
                print(seed, epoch, best, flush=True)
    del model, optimizer
    result = evaluate_model(weights, out)
    return dict(seed=seed, epoch=best_epoch, **result["fixed_summary"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fov-only", action="store_true", help="B1: restrict BCE to the DRIVE field of view")
    fov_only = parser.parse_args().fov_only
    rows = audit()
    if rows != json.loads((ROOT / "outputs/E01/split.json").read_text(encoding="utf8")):
        raise ValueError("Data changed since E01")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    out = ROOT / ("outputs/B1" if fov_only else "outputs/E05") / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    config = dict(training=TRAIN, validation=VALID, threshold=THRESHOLD, epochs=EPOCHS,
                  seeds=SEEDS, batch=BATCH, torch=torch.__version__, monai=monai.__version__,
                  device=str(device), loss="BCE FOV" if fov_only else "BCE full image", optimizer="Adam lr=0.001 wd=5e-5",
                  selection="earliest maximum validation macro Dice")
    (out / "protocol.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    print(out, flush=True)
    xs, ys, *extra = [torch.stack(t) for t in zip(*samples(TRAIN, device, True, fov_only))]
    fovs = extra[0] if fov_only else None
    if fov_only and (fovs.sum(dim=(1, 2)) == 0).any():
        raise ValueError("Empty training FOV")
    validation_set = list(samples(VALID, device, False))
    results = []
    for seed in SEEDS:
        results.append(train(seed, out / str(seed), device, xs, ys, validation_set, fovs))
        (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    scores = [r["macro_dice"] for r in results]
    print(out, np.mean(scores), np.std(scores, ddof=1))


if __name__ == "__main__":
    main()
