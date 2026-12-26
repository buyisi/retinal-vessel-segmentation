"""Train B0 through B11 from scratch. Historical train.py stays separate."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import argparse
import csv
import json
import random
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
import monai
from PIL import Image
from drive_protocol import (ROOT, TRAIN, VALID, SIZE, THRESHOLD, audit, binary,
                            input_tensor, mask, pairs, restore)
from evaluate_drive import make_model, evaluate_model, _counts, _metrics_from_counts

SEEDS = (42, 123, 2026)
EPOCHS = 200
BATCH = 4
B8_SIZE = (592, 592)
# Epoch 1 uses Adam's initial rate. The final epoch uses eta_min.
B6_SCHEDULE = dict(name="CosineAnnealingLR", T_max=EPOCHS - 1, eta_min=1e-5, step="epoch")
B7_SCHEDULE = dict(name="CosineAnnealingLR", hold_epochs=150, T_max=EPOCHS - 150,
                   eta_min=1e-4, step="epoch")


def training_mask(path, device, size):
    with Image.open(path) as im:
        pixels = np.asarray(im.convert("L").resize(size, Image.Resampling.NEAREST)) >= 128
    return torch.tensor(pixels, dtype=torch.float32, device=device)


def samples(ids, device, training, fov_only=False, *, size=SIZE):
    for _, path, label, fov in pairs(ids):
        with Image.open(path) as im:
            x = input_tensor(im, size).to(device)
        if training:
            sample = (x, training_mask(label, device, size))
            if fov_only:
                sample += (training_mask(fov, device, size),)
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


GEOMETRY = dict(horizontal_flip=0.5, degrees=15, padding="zeros")


LIGHTING = dict(probability=0.5, brightness=[0.9, 1.1], contrast=[0.9, 1.1],
                center="per-channel spatial mean", order="contrast then brightness")


def augment_lighting(images, generator):
    """Joint per-image gate, independent factors shared across RGB channels."""
    draws = torch.rand((3, len(images), 1, 1, 1), generator=generator).to(images.device)
    apply, brightness, contrast = draws.unbind()
    b_min, b_max = LIGHTING["brightness"]
    c_min, c_max = LIGHTING["contrast"]
    brightness = b_min + brightness * (b_max - b_min)
    contrast = c_min + contrast * (c_max - c_min)
    center = images.mean(dim=(-2, -1), keepdim=True)
    adjusted = ((images - center) * contrast + center) * brightness
    return torch.where(apply < LIGHTING["probability"], adjusted.clamp(0, 1), images)


def augment_geometry(images, labels, generator):
    """One shared sampling grid per image/label pair; no validation transforms."""
    n = len(images)
    angle = (torch.rand(n, generator=generator) * 2 - 1) * np.deg2rad(GEOMETRY["degrees"])
    flip = torch.rand(n, generator=generator) < GEOMETRY["horizontal_flip"]
    sign = torch.where(flip, -1., 1.)
    c, s = angle.cos(), angle.sin()
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = sign * c, -sign * s
    theta[:, 1, 0], theta[:, 1, 1] = s, c
    grid = F.affine_grid(theta.to(images.device), images.shape, align_corners=False)
    opts = dict(padding_mode=GEOMETRY["padding"], align_corners=False)
    return (F.grid_sample(images, grid, mode="bilinear", **opts),
            F.grid_sample(labels[:, None], grid, mode="nearest", **opts)[:, 0])


B4_LOSS = dict(bce_weight=0.5, dice_weight=0.5, smooth=1e-6, scope="full image, per-image soft Dice")


def soft_dice_loss(logits, labels):
    """Use continuous vessel probabilities; the fixed threshold is only for evaluation."""
    probability = logits.sigmoid()
    overlap = (probability * labels).sum(dim=(-2, -1))
    mass = probability.sum(dim=(-2, -1)) + labels.sum(dim=(-2, -1))
    eps = B4_LOSS["smooth"]
    return (1 - (2 * overlap + eps) / (mass + eps)).mean()


B5_LOSS = dict(alpha_fp=0.6, beta_fn=0.4, smooth=1e-6, scope="full image, per-image Tversky")


def tversky_loss(logits, labels):
    """Penalize soft false positives more heavily than false negatives."""
    p = logits.sigmoid()
    tp = (p * labels).sum(dim=(-2, -1))
    fp = (p * (1 - labels)).sum(dim=(-2, -1))
    fn = ((1 - p) * labels).sum(dim=(-2, -1))
    eps = B5_LOSS["smooth"]
    denominator = tp + B5_LOSS["alpha_fp"] * fp + B5_LOSS["beta_fn"] * fn
    return (1 - (tp + eps) / (denominator + eps)).mean()


def train(seed, out, device, xs, ys, validation_set, fovs=None, *,
          geometry=False, lighting=False, bce_dice=False, tversky=False, schedule=None,
          attention=False, multiscale=False, final_only=False):
    if final_only and (validation_set is not None or bce_dice or tversky or schedule):
        raise ValueError("Fixed-epoch B12 training requires BCE and no validation data")
    out.mkdir(exist_ok=final_only)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    augmentation_rng = torch.Generator().manual_seed(seed + 10000)
    model = make_model(device, attention=attention, multiscale=multiscale)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=5e-5)
    scheduler = None
    if schedule:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=schedule["T_max"], eta_min=schedule["eta_min"])
    best = -1
    weights = out / "best.pth"
    with (out / "history.csv").open("w", newline="") as f:
        log = csv.writer(f)
        columns = ["epoch", "train_tversky_loss" if tversky else "train_bce", "validation_macro_dice"]
        if bce_dice:
            columns.extend(["train_soft_dice_loss", "train_combined_loss"])
        if schedule:
            columns.append("learning_rate")
        log.writerow(columns[:2] if final_only else columns)
        for epoch in range(1, EPOCHS + 1):
            model.train()
            total = total_bce = total_dice = 0
            for idx in torch.randperm(len(xs), generator=order).split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                images, labels = xs[idx], ys[idx]
                if geometry:
                    images, labels = augment_geometry(images, labels, augmentation_rng)
                elif lighting:
                    images = augment_lighting(images, augmentation_rng)
                logits = model(images).squeeze(1)
                bce = torch.nn.functional.binary_cross_entropy_with_logits
                if tversky:
                    loss = tversky_loss(logits, labels)
                elif bce_dice:
                    pixel_loss = bce(logits, labels)
                    overlap_loss = soft_dice_loss(logits, labels)
                    loss = B4_LOSS["bce_weight"] * pixel_loss + B4_LOSS["dice_weight"] * overlap_loss
                    total_bce += pixel_loss.item() * len(idx)
                    total_dice += overlap_loss.item() * len(idx)
                elif fovs is None:
                    loss = bce(logits, labels)
                else:
                    # Normalize by the number of in-field pixels in this batch.
                    valid = fovs[idx]
                    loss = (bce(logits, labels, reduction="none") * valid).sum() / valid.sum()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(idx)
            if final_only:
                log.writerow([epoch, total / len(xs)])
                if epoch % 50 == 0:
                    f.flush()
                    print(epoch, round(total / len(xs), 5), flush=True)
                continue
            score = validation(model, validation_set)
            if bce_dice:
                log.writerow([epoch, total_bce / len(xs), score, total_dice / len(xs), total / len(xs)])
            elif schedule:
                log.writerow([epoch, total / len(xs), score, optimizer.param_groups[0]["lr"]])
                if schedule.get("hold_epochs", 1) <= epoch < EPOCHS:
                    scheduler.step()
            else:
                log.writerow([epoch, total / len(xs), score])
            f.flush()
            if score > best:
                best, best_epoch = score, epoch
                torch.save(model.state_dict(), weights)
            if epoch % 25 == 0 or epoch == 1:
                print(seed, epoch, best, flush=True)
    if final_only:
        pending = out / "final.tmp"
        torch.save(model.state_dict(), pending)
        pending.replace(out / "final.pth")
        return
    del model, optimizer, scheduler
    result = evaluate_model(weights, out, model_size=tuple(xs.shape[-2:])[::-1],
                            attention=attention, multiscale=multiscale)
    return dict(seed=seed, epoch=best_epoch, **result["fixed_summary"])


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--multiscale", action="store_true", help="B10: three dilated branches on the first skip")
    group.add_argument("--attention", action="store_true", help="B9: additive spatial gates on all four U-Net skips")
    group.add_argument("--geometry-high-res", action="store_true", help="B11: B2 paired geometry at B8 resolution")
    group.add_argument("--high-res", action="store_true", help="B8: 592 x 592 inputs with full-image BCE")
    group.add_argument("--delayed-cosine", action="store_true",
                       help="B7: hold 0.001 for 150 epochs, then cosine decay to 0.0001")
    group.add_argument("--cosine", action="store_true", help="B6: cosine decay from 0.001 to 0.00001")
    group.add_argument("--tversky", action="store_true", help="B5: full-image Tversky, FP=0.6 FN=0.4")
    group.add_argument("--bce-dice", action="store_true", help="B4: equal BCE and soft Dice weights")
    group.add_argument("--lighting", action="store_true", help="B3: random brightness and contrast")
    group.add_argument("--geometry", action="store_true", help="B2: paired horizontal flips and rotations")
    group.add_argument("--fov-only", action="store_true", help="B1: restrict BCE to the DRIVE field of view")
    args = parser.parse_args()
    fov_only = args.fov_only
    rows = audit()
    if rows != json.loads((ROOT / "outputs/E01/split.json").read_text(encoding="utf8")):
        raise ValueError("Data changed since E01")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    experiment = "E05"
    geometry = args.geometry or args.geometry_high_res
    size = B8_SIZE if args.high_res or args.geometry_high_res else SIZE
    if args.geometry_high_res:
        experiment = "B11"
    elif args.multiscale:
        experiment = "B10"
    elif args.attention:
        experiment = "B9"
    elif args.high_res:
        experiment = "B8"
    elif args.delayed_cosine:
        experiment = "B7"
    elif args.cosine:
        experiment = "B6"
    elif args.tversky:
        experiment = "B5"
    elif args.bce_dice:
        experiment = "B4"
    elif args.lighting:
        experiment = "B3"
    elif args.geometry:
        experiment = "B2"
    elif fov_only:
        experiment = "B1"
    out = ROOT / "outputs" / experiment / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    config = dict(training=TRAIN, validation=VALID, threshold=THRESHOLD, epochs=EPOCHS,
                  seeds=SEEDS, batch=BATCH, torch=torch.__version__, monai=monai.__version__,
                  device=str(device), loss="BCE FOV" if fov_only else "BCE full image", optimizer="Adam lr=0.001 wd=5e-5",
                  selection="earliest maximum validation macro Dice")
    if args.multiscale:
        config["multiscale"] = True
    elif args.attention:
        config["attention"] = True
    elif args.high_res or args.geometry_high_res:
        config["model_size"] = size
    elif args.delayed_cosine:
        config["scheduler"] = B7_SCHEDULE
    elif args.cosine:
        config["scheduler"] = B6_SCHEDULE
    elif args.tversky:
        config["loss"] = B5_LOSS
    elif args.bce_dice:
        config["loss"] = B4_LOSS
    if args.lighting:
        config["lighting"] = LIGHTING
    if geometry:
        config["geometry"] = GEOMETRY
    (out / "protocol.json").write_text(json.dumps(config, indent=2), encoding="utf8")
    print(out, flush=True)
    xs, ys, *extra = [torch.stack(t) for t in zip(*samples(TRAIN, device, True, fov_only, size=size))]
    fovs = extra[0] if fov_only else None
    if fov_only and (fovs.sum(dim=(1, 2)) == 0).any():
        raise ValueError("Empty training FOV")
    validation_set = list(samples(VALID, device, False, size=size))
    results = []
    for seed in SEEDS:
        results.append(train(seed, out / str(seed), device, xs, ys, validation_set, fovs,
                             geometry=geometry, lighting=args.lighting,
                             bce_dice=args.bce_dice, tversky=args.tversky,
                             schedule=config.get("scheduler"), attention=args.attention,
                             multiscale=args.multiscale))
        (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    scores = [r["macro_dice"] for r in results]
    print(out, np.mean(scores), np.std(scores, ddof=1))


if __name__ == "__main__":
    main()
