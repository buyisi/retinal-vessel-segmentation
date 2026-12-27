"""Pixel-aligned comparison between a U-Net vessel mask and a manual reference."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image


def _png_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def compare_prediction_to_manual(
    input_image_bytes,
    prediction_path,
    manual_label_bytes,
    fov_mask_path=None,
    binary_threshold=128,
):
    """Compare same-sized masks and return metrics plus visualization PNG bytes."""
    prediction_path = Path(prediction_path)
    if not prediction_path.is_file():
        raise FileNotFoundError(f"预测分割图不存在：{prediction_path}")

    with Image.open(BytesIO(input_image_bytes)) as opened_input:
        original_image = opened_input.convert("RGB")
        original_image.load()
    with Image.open(prediction_path) as opened_prediction:
        prediction_image = opened_prediction.convert("L")
        prediction_image.load()
    with Image.open(BytesIO(manual_label_bytes)) as opened_label:
        manual_image = opened_label.convert("L")
        manual_image.load()

    expected_size = original_image.size
    if prediction_image.size != expected_size:
        raise ValueError(f"预测图尺寸 {prediction_image.size} 与原图 {expected_size} 不一致。")
    if manual_image.size != expected_size:
        raise ValueError(
            f"人工标注尺寸 {manual_image.size} 与原图 {expected_size} 不一致。"
            "请提供与原图同尺寸、同方向、未裁剪的金标；程序不会静默拉伸标注。"
        )

    prediction = np.asarray(prediction_image) >= binary_threshold
    labels = np.asarray(manual_image)
    levels = np.unique(labels)
    if len(levels) > 2 or (len(levels) == 2 and not (levels[0] == 0 and levels[1] in (1, 255))):
        raise ValueError("请使用二值金标，黑色背景为 0，白色血管为 1 或 255。请勿上传原图或概率图。")
    reference = labels > 0

    fov_applied = False
    if fov_mask_path:
        fov_path = Path(fov_mask_path)
        if fov_path.is_file():
            with Image.open(fov_path) as opened_fov:
                fov_image = opened_fov.convert("L")
                fov_image.load()
            if fov_image.size != expected_size:
                raise ValueError(f"FOV 遮罩尺寸 {fov_image.size} 与原图 {expected_size} 不一致。")
            valid = np.asarray(fov_image) > 0
            fov_applied = True
        else:
            valid = np.ones((expected_size[1], expected_size[0]), dtype=bool)
    else:
        valid = np.ones((expected_size[1], expected_size[0]), dtype=bool)

    from scipy.ndimage import distance_transform_edt
    from skimage.morphology import skeletonize

    if not np.any(reference & valid) or (reference[valid]).all():
        raise ValueError("有效区域的标注必须同时包含血管和背景，不能使用空图或视野掩膜。")
    center = skeletonize(reference) & valid
    distance = distance_transform_edt(reference)
    points = {}
    for size, region in (("thin", distance <= 2), ("thick", distance > 2)):
        selected = center & region
        points[size + "_points"] = int(selected.sum())
        points[size + "_hits"] = int((selected & prediction).sum())
        points[size + "_recall"] = float(prediction[selected].mean()) if selected.any() else None

    tp_mask = prediction & reference & valid
    fp_mask = prediction & ~reference & valid
    fn_mask = ~prediction & reference & valid
    tn_mask = ~prediction & ~reference & valid

    tp = int(np.count_nonzero(tp_mask))
    fp = int(np.count_nonzero(fp_mask))
    fn = int(np.count_nonzero(fn_mask))
    tn = int(np.count_nonzero(tn_mask))
    valid_pixels = int(np.count_nonzero(valid))

    dice_denominator = 2 * tp + fp + fn
    union_denominator = tp + fp + fn
    dice = 2 * tp / dice_denominator if dice_denominator else 1.0
    iou = tp / union_denominator if union_denominator else 1.0
    sensitivity = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    accuracy = (tp + tn) / valid_pixels if valid_pixels else 0.0

    ignored_gold_pixels = int(np.count_nonzero(reference & ~valid))
    predicted_percent = 100 * (tp + fp) / valid_pixels if valid_pixels else 0.0
    reference_percent = 100 * (tp + fn) / valid_pixels if valid_pixels else 0.0

    base = np.asarray(original_image, dtype=np.float32)
    overlay = base.copy()
    alpha = 0.58
    colors = (
        (tp_mask, np.array([0, 210, 80], dtype=np.float32)),
        (fp_mask, np.array([255, 45, 45], dtype=np.float32)),
        (fn_mask, np.array([40, 115, 255], dtype=np.float32)),
    )
    for region, color in colors:
        overlay[region] = (1 - alpha) * overlay[region] + alpha * color

    overlay_image = Image.fromarray(np.clip(overlay, 0, 255).astype(np.uint8))
    prediction_binary = Image.fromarray(prediction.astype(np.uint8) * 255, mode="L")
    reference_binary = Image.fromarray(reference.astype(np.uint8) * 255, mode="L")

    return {
        "width": expected_size[0],
        "height": expected_size[1],
        **points,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "valid_pixels": valid_pixels,
        "dice": dice,
        "iou": iou,
        "sensitivity": sensitivity,
        "precision": precision,
        "specificity": specificity,
        "accuracy": accuracy,
        "predicted_vessel_percent": predicted_percent,
        "manual_vessel_percent": reference_percent,
        "ignored_manual_vessel_pixels_outside_fov": ignored_gold_pixels,
        "fov_mask_applied": fov_applied,
        "prediction_mask_png": _png_bytes(prediction_binary),
        "manual_mask_png": _png_bytes(reference_binary),
        "error_overlay_png": _png_bytes(overlay_image),
    }
