"""Multi-metric evaluation on the ten-image DRIVE training validation split.

The held-out images are the last ten entries from the same glob sequence used by
train.py. Metrics are computed only inside each image's field-of-view mask.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from monai.networks.nets import UNet


PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_ROOT = PROJECT_ROOT / "data" / "DRIVE" / "training" / "images"
LABEL_ROOT = PROJECT_ROOT / "data" / "DRIVE" / "training" / "1st_manual"
MASK_ROOT = PROJECT_ROOT / "data" / "DRIVE" / "training" / "mask"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "evaluation"
MODEL_SIZE = (512, 512)
THRESHOLDS = tuple(round(value / 100, 2) for value in range(5, 100, 5))


def make_model(device):
    return UNet(
        spatial_dims=2,
        in_channels=3,
        out_channels=1,
        channels=(16, 32, 64, 128, 256),
        strides=(2, 2, 2, 2),
        num_res_units=2,
    ).to(device)


def _image_id(path):
    return Path(path).stem.split("_")[0]


def _sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_validation_pairs():
    """Match labels and FOV masks by ID while retaining train.py's image order."""
    image_files = list(Path(IMAGE_ROOT).glob("*training.tif"))
    label_files = list(Path(LABEL_ROOT).glob("*manual1.gif"))

    if len(image_files) != 20 or len(label_files) != 20:
        raise RuntimeError(
            "Expected 20 DRIVE training images and 20 first-observer labels; "
            f"found {len(image_files)} images and {len(label_files)} labels."
        )

    labels_by_id = {}
    for label_path in label_files:
        label_id = _image_id(label_path)
        if label_id in labels_by_id:
            raise RuntimeError(f"Duplicate label ID: {label_id}")
        labels_by_id[label_id] = label_path

    pairs = []
    for image_path in image_files:
        image_id = _image_id(image_path)
        label_path = labels_by_id.get(image_id)
        if label_path is None:
            raise RuntimeError(f"No manual label matches image ID {image_id}.")

        fov_path = MASK_ROOT / f"{image_path.stem}_mask.gif"
        if not fov_path.is_file():
            raise FileNotFoundError(f"FOV mask not found: {fov_path}")
        pairs.append((image_id, image_path, label_path, fov_path))

    # train.py takes images[-10:] for validation. Keep that exact ordering.
    validation_pairs = pairs[-10:]
    if len(validation_pairs) != 10:
        raise RuntimeError(f"Expected 10 validation pairs, found {len(validation_pairs)}.")
    return validation_pairs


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


def evaluate_model(weights_path=None, output_dir=None):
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
    model = make_model(device)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    _sync_if_cuda(device)
    model_load_seconds = perf_counter() - load_started

    warmup_tensor = torch.zeros((1, 3, *MODEL_SIZE), dtype=torch.float32, device=device)
    with torch.inference_mode():
        warmup_started = perf_counter()
        model(warmup_tensor)
        _sync_if_cuda(device)
        warmup_seconds = perf_counter() - warmup_started

        image_results = []
        for image_id, image_path, label_path, fov_path in validation_pairs:
            with Image.open(image_path) as opened_image:
                base_image = opened_image.convert("RGB").resize(
                    MODEL_SIZE, Image.Resampling.BICUBIC
                )
            image_array = np.asarray(base_image, dtype=np.float32) / 255.0
            image_tensor = torch.from_numpy(
                image_array.transpose((2, 0, 1))
            ).unsqueeze(0).to(device)

            with Image.open(label_path) as opened_label:
                target = np.asarray(
                    opened_label.convert("L").resize(
                        MODEL_SIZE, Image.Resampling.NEAREST
                    )
                ) > 0
            with Image.open(fov_path) as opened_mask:
                valid = np.asarray(
                    opened_mask.convert("L").resize(
                        MODEL_SIZE, Image.Resampling.NEAREST
                    )
                ) > 0

            if target.shape != valid.shape or target.shape != MODEL_SIZE[::-1]:
                raise RuntimeError(f"Unexpected label or FOV dimensions for {image_id}.")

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
                    "probability": probability,
                    "inference_seconds": inference_seconds,
                }
            )

    per_image_rows = []
    rows_by_threshold = {threshold: [] for threshold in THRESHOLDS}
    for image_result in image_results:
        for threshold in THRESHOLDS:
            prediction = image_result["probability"] >= threshold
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
    best_summary = max(
        summary_rows,
        key=lambda row: (
            row["macro_dice"],
            -abs(row["threshold"] - 0.30),
        ),
    )
    selected_threshold = best_summary["threshold"]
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
            "Last 10 DRIVE training images in the same glob order used by train.py; "
            "metrics use only pixels inside each FOV mask."
        ),
        "validation_image_ids": [pair[0] for pair in validation_pairs],
        "model_size": list(MODEL_SIZE),
        "device": str(device),
        "weights_file": weights_path.name,
        "weights_sha256": _sha256_file(weights_path),
        "best_threshold_by_macro_dice": selected_threshold,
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
        "best_threshold": selected_threshold,
        "best_summary": best_summary,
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
    args = parser.parse_args()

    report = evaluate_model(weights_path=args.weights, output_dir=args.output_dir)
    print("Evaluation split: 10-image DRIVE training validation set (FOV only)")
    print(f"Device: {report['device']}")
    print(f"Best validation threshold by macro Dice: {report['best_threshold']:.2f}")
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


