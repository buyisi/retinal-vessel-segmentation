"""Fixed-threshold DRIVE validation with auxiliary threshold curves."""

from drive_protocol import VALID, SIZE, THRESHOLD, pairs, mask, input_tensor, restore, binary
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from PIL import Image
from monai.networks.nets import UNet


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "evaluation_v11"
MODEL_SIZE = SIZE
THRESHOLDS = tuple(round(value / 100, 2) for value in range(5, 100, 5))


class AttentionSkip(nn.Module):
    """Gate the encoder features using the aligned deeper features before concatenation."""

    def __init__(self, submodule, channels, deeper_channels):
        super().__init__()
        self.submodule = submodule
        hidden = channels // 2
        self.encoder_proj = nn.Conv2d(channels, hidden, 1)
        self.context_proj = nn.Conv2d(deeper_channels, hidden, 1)
        self.score = nn.Conv2d(hidden, 1, 1)

    def forward(self, x):
        context = self.submodule(x)
        features = torch.relu(self.encoder_proj(x) + self.context_proj(context))
        attention = torch.sigmoid(self.score(features))
        return torch.cat((attention * x, context), dim=1)


class MultiScaleSkip(nn.Module):
    """Fuse local and wider context on the highest-resolution skip only."""

    def __init__(self, submodule):
        super().__init__()
        self.submodule = submodule
        self.branches = nn.ModuleList(
            nn.Conv2d(16, 8, kernel_size=3, dilation=d, padding=d) for d in (1, 2, 3))
        self.fuse = nn.Conv2d(24, 16, kernel_size=1, bias=False)
        # At initialization the residual is zero, reproducing B0 exactly.
        nn.init.zeros_(self.fuse.weight)

    def forward(self, x):
        context = self.submodule(x)
        scales = torch.cat([torch.relu(branch(x)) for branch in self.branches], dim=1)
        return torch.cat((x + self.fuse(scales), context), dim=1)


def make_model(device, *, attention=False, multiscale=False):
    if attention and multiscale:
        raise ValueError("B9 and B10 are separate experiments")
    model = UNet(
        spatial_dims=2,
        in_channels=3,
        out_channels=1,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    )
    if attention:
        # Build the complete B0 backbone first to preserve seeded initialization.
        block = model.model
        for width, deeper in ((16, 16), (32, 32), (64, 64), (128, 256)):
            child = block[1].submodule
            block[1] = AttentionSkip(child, width, deeper)
            block = child
    if multiscale:
        model.model[1] = MultiScaleSkip(model.model[1].submodule)
    return model.to(device)


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_validation_pairs():
    return list(pairs(VALID))


def _sync_if_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _counts(prediction, target, valid):
    return {
        "tp": int(np.count_nonzero(prediction & target & valid)),
        "fp": int(np.count_nonzero(prediction & ~target & valid)),
        "fn": int(np.count_nonzero(~prediction & target & valid)),
        "tn": int(np.count_nonzero(~prediction & ~target & valid)),
        "valid_pixels": int(np.count_nonzero(valid)),
    }


def _metrics_from_counts(counts):
    tp, fp, fn, tn = (
        counts["tp"],
        counts["fp"],
        counts["fn"],
        counts["tn"],
    )
    valid_pixels = counts["valid_pixels"]

    overlap_denominator = 2 * tp + fp + fn
    union_denominator = tp + fp + fn
    sensitivity_denominator = tp + fn
    precision_denominator = tp + fp
    specificity_denominator = tn + fp

    dice = 2 * tp / overlap_denominator if overlap_denominator else 1.0
    iou = tp / union_denominator if union_denominator else 1.0
    sensitivity = tp / sensitivity_denominator if sensitivity_denominator else 0.0
    precision = tp / precision_denominator if precision_denominator else 0.0
    specificity = tn / specificity_denominator if specificity_denominator else 0.0
    accuracy = (tp + tn) / valid_pixels if valid_pixels else 0.0

    return {
        "dice": dice,
        "iou": iou,
        "sensitivity": sensitivity,
        "precision": precision,
        "specificity": specificity,
        "accuracy": accuracy,
        "ground_truth_vessel_percent": (
            100 * (tp + fn) / valid_pixels if valid_pixels else 0.0
        ),
        "predicted_vessel_percent": (
            100 * (tp + fp) / valid_pixels if valid_pixels else 0.0
        ),
    }


def _summarize_threshold(threshold, rows):
    image_count = len(rows)
    summed_counts = {
        key: sum(row[key] for row in rows)
        for key in ("tp", "fp", "fn", "tn", "valid_pixels")
    }
    pooled = _metrics_from_counts(summed_counts)

    summary = {
        "threshold": threshold,
        "image_count": image_count,
        "pooled_dice": pooled["dice"],
        "pooled_iou": pooled["iou"],
        "pooled_sensitivity": pooled["sensitivity"],
        "pooled_precision": pooled["precision"],
        "pooled_specificity": pooled["specificity"],
        "pooled_accuracy": pooled["accuracy"],
    }
    for metric in (
        "dice",
        "iou",
        "sensitivity",
        "precision",
        "specificity",
        "accuracy",
        "ground_truth_vessel_percent",
        "predicted_vessel_percent",
    ):
        values = [row[metric] for row in rows]
        summary[f"macro_{metric}"] = float(np.mean(values))
        summary[f"std_{metric}"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0

    return summary


def _write_error_overlay(base_image, target, valid, probability, threshold, output_path):
    prediction = probability >= threshold
    true_positive = prediction & target & valid
    false_positive = prediction & ~target & valid
    false_negative = ~prediction & target & valid

    base = np.asarray(base_image.convert("RGB"), dtype=np.float32)
    overlay = base.copy()
    alpha = 0.55
    colors = (
        (true_positive, np.array([0, 210, 70], dtype=np.float32)),
        (false_positive, np.array([255, 45, 45], dtype=np.float32)),
        (false_negative, np.array([50, 115, 255], dtype=np.float32)),
    )
    for region, color in colors:
        overlay[region] = (1 - alpha) * overlay[region] + alpha * color

    Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8)).save(output_path)


def evaluate_model(weights_path=None, output_dir=None, *, model_size=MODEL_SIZE, attention=False, multiscale=False):
    """Evaluate all thresholds and write per-image, aggregate, and visual reports."""
    weights_path = Path(weights_path) if weights_path else (
        PROJECT_ROOT / "best_metric_model_segmentation2d_dict.pth"
    )
    if not weights_path.is_absolute():
        weights_path = PROJECT_ROOT / weights_path
    if not weights_path.is_file():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")

    output_dir = Path(output_dir) if output_dir else OUTPUT_ROOT
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    validation_pairs = get_validation_pairs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    load_started = perf_counter()
    model = make_model(device, attention=attention, multiscale=multiscale)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    _sync_if_cuda(device)
    model_load_seconds = perf_counter() - load_started

    warmup_tensor = torch.zeros((1, 3, *model_size[::-1]), dtype=torch.float32, device=device)
    with torch.inference_mode():
        warmup_started = perf_counter()
        model(warmup_tensor)
        _sync_if_cuda(device)
        warmup_seconds = perf_counter() - warmup_started

        image_results = []
        for image_id, image_path, label_path, fov_path in validation_pairs:
            with Image.open(image_path) as opened_image:
                base_image = opened_image.convert("RGB")
            image_tensor = input_tensor(base_image, model_size).unsqueeze(0).to(device)
            target, valid = mask(label_path), mask(fov_path)
            if target.shape != valid.shape or target.shape != base_image.size[::-1]:
                raise ValueError(f"Misaligned masks for {image_id}")

            _sync_if_cuda(device)
            inference_started = perf_counter()
            probability = torch.sigmoid(model(image_tensor))[0, 0].cpu().numpy()
            _sync_if_cuda(device)
            inference_seconds = perf_counter() - inference_started

            image_results.append(
                {
                    "image_id": image_id,
                    "base_image": base_image,
                    "target": target,
                    "valid": valid,
                    "probability": restore(probability, base_image.size),
                    "inference_seconds": inference_seconds,
                }
            )

    per_image_rows = []
    rows_by_threshold = {threshold: [] for threshold in THRESHOLDS}
    for image_result in image_results:
        for threshold in THRESHOLDS:
            prediction = binary(image_result["probability"], threshold)
            counts = _counts(
                prediction,
                image_result["target"],
                image_result["valid"],
            )
            metrics = _metrics_from_counts(counts)
            row = {
                "image_id": image_result["image_id"],
                "threshold": threshold,
                **counts,
                **metrics,
                "inference_seconds": image_result["inference_seconds"],
            }
            per_image_rows.append(row)
            rows_by_threshold[threshold].append(row)

    summary_rows = [
        _summarize_threshold(threshold, rows_by_threshold[threshold])
        for threshold in THRESHOLDS
    ]
    selected_threshold = THRESHOLD
    selected_rows = [
        row for row in rows_by_threshold[selected_threshold]
    ]
    ranked_rows = sorted(selected_rows, key=lambda row: row["dice"])
    error_examples = (
        ("worst_dice", ranked_rows[0]),
        ("median_dice", ranked_rows[len(ranked_rows) // 2]),
        ("best_dice", ranked_rows[-1]),
    )

    error_files = []
    for category, row in error_examples:
        matching_image = next(
            result for result in image_results if result["image_id"] == row["image_id"]
        )
        output_path = output_dir / f"error_{category}_{row['image_id']}.png"
        _write_error_overlay(
            base_image=matching_image["base_image"],
            target=matching_image["target"],
            valid=matching_image["valid"],
            probability=matching_image["probability"],
            threshold=selected_threshold,
            output_path=output_path,
        )
        error_files.append(
            {
                "category": category,
                "image_id": row["image_id"],
                "dice": row["dice"],
                "path": str(output_path),
            }
        )

    per_image_csv = output_dir / "per_image_metrics.csv"
    with per_image_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(per_image_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_image_rows)

    summary_csv = output_dir / "threshold_summary.csv"
    with summary_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    inference_times = [result["inference_seconds"] for result in image_results]
    latency = {
        "model_load_seconds": model_load_seconds,
        "warmup_seconds": warmup_seconds,
        "mean_inference_seconds": float(np.mean(inference_times)),
        "median_inference_seconds": float(np.median(inference_times)),
        "p95_inference_seconds": float(np.percentile(inference_times, 95)),
        "images_per_second_after_warmup": (
            float(len(inference_times) / sum(inference_times))
            if sum(inference_times) > 0
            else 0.0
        ),
    }

    metadata = {
        "evaluation_type": "validation",
        "split_description": (
            "IDs 31-40, original resolution, float32 bilinear probability resize; "
            "metrics use only pixels inside each FOV mask."
        ),
        "validation_image_ids": [pair[0] for pair in validation_pairs],
        "model_size": list(model_size),
        "attention": attention,
        "multiscale": multiscale,
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": str(device),
        "weights_file": weights_path.name,
        "weights_sha256": _sha256_file(weights_path),
        "fixed_threshold": selected_threshold,
        "warning": (
            "This is validation-set model-selection evidence, not an independent test score. "
            "The local DRIVE test folder has no vessel ground-truth labels."
        ),
        "latency": latency,
        "per_image_csv": str(per_image_csv),
        "threshold_summary_csv": str(summary_csv),
        "error_examples": error_files,
    }
    metadata_path = output_dir / "evaluation_report.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "device": str(device),
        "image_count": len(validation_pairs),
        "validation_image_ids": metadata["validation_image_ids"],
        "summary_rows": summary_rows,
        "per_image_rows": per_image_rows,
        "fixed_threshold": selected_threshold,
        "fixed_summary": next(r for r in summary_rows if r["threshold"] == THRESHOLD),
        "latency": latency,
        "error_examples": error_files,
        "per_image_csv": str(per_image_csv),
        "summary_csv": str(summary_csv),
        "metadata_json": str(metadata_path),
        "output_dir": str(output_dir),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate DRIVE vessel segmentation with multiple metrics."
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=PROJECT_ROOT / "best_metric_model_segmentation2d_dict.pth",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_ROOT,
    )
    architecture = parser.add_mutually_exclusive_group()
    architecture.add_argument("--multiscale", action="store_true", help="Evaluate B10 multiscale weights")
    architecture.add_argument("--attention", action="store_true", help="Evaluate B9 attention weights")
    args = parser.parse_args()

    report = evaluate_model(weights_path=args.weights, output_dir=args.output_dir,
                            attention=args.attention, multiscale=args.multiscale)
    print("Evaluation split: 10-image DRIVE training validation set (FOV only)")
    print(f"Device: {report['device']}")
    print(f"Fixed comparison threshold: {report['fixed_threshold']:.2f}")
    print(
        "threshold  macro_Dice  macro_IoU  macro_Sens  macro_Prec  macro_Spec  "
        "pooled_Dice"
    )
    for row in report["summary_rows"]:
        print(
            f"{row['threshold']:.2f}       "
            f"{row['macro_dice']:.4f}      "
            f"{row['macro_iou']:.4f}    "
            f"{row['macro_sensitivity']:.4f}     "
            f"{row['macro_precision']:.4f}     "
            f"{row['macro_specificity']:.4f}     "
            f"{row['pooled_dice']:.4f}"
        )
    print(
        "Latency after warm-up: "
        f"median {report['latency']['median_inference_seconds']:.4f} s/image"
    )
    print(f"Per-image CSV: {report['per_image_csv']}")
    print(f"Threshold summary CSV: {report['summary_csv']}")
    print(f"Report JSON: {report['metadata_json']}")
    print("Note: validation metrics are not an independent test score.")


if __name__ == "__main__":
    main()


