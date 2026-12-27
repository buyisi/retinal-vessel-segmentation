"""Local B15 segmentation modes and aligned comparisons."""

from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import streamlit as st

from comparison import compare_prediction_to_manual
from drive_protocol import ROOT, input_tensor, restore, mask, binary

from version_library import versions

# Each allowed ID maps to immutable, hash-pinned checkpoints. There is no write API.
FIXED = ("B14-123", "B14-ensemble", "B14-42", "B14-2026", "B10-42", "B10-123", "B10-2026", "V1.0")
MODES = ("V1.0", "B14-123", "B14-ensemble")


def available(uid):
    return uid in FIXED and all((ROOT / m["file"]).is_file() for m in versions()[uid]["weights"])


@st.cache_resource(max_entries=4)
def load_network(path, digest, modified, multiscale):
    import torch
    from evaluate_drive import make_model, _sha256_file

    if not digest or _sha256_file(path) != digest:
        raise ValueError("已发布模型的权重校验未通过，已停止推理。")
    model = make_model("cuda" if torch.cuda.is_available() else "cpu", multiscale=multiscale)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def predict(data, matched, mode, folder, benchmark=False):
    import torch
    from evaluate_drive import _sync_if_cuda

    if mode not in FIXED:
        raise ValueError("仅支持已发布版本")
    record = versions()[mode]
    threshold = record["threshold"]
    size = (record["config"]["size"],) * 2
    weights = [(ROOT / w["file"], w["sha256"]) for w in record["weights"]]
    models = [
        load_network(p, digest, p.stat().st_mtime_ns, record["experiment"] == "B10")
        for p, digest in weights
    ]
    device = next(models[0].parameters()).device
    with Image.open(BytesIO(data)) as im:
        original = im.size
        x = input_tensor(im, size).unsqueeze(0).to(device)
    times = []
    with torch.inference_mode():
        for _ in range(6 if benchmark else 1):
            _sync_if_cuda(device)
            start = perf_counter()
            maps = [net(x).sigmoid()[0, 0] for net in models]
            prob = maps[0] if len(maps) == 1 else torch.stack(maps).mean(0)
            _sync_if_cuda(device)
            times.append(perf_counter() - start)
        prob = restore(prob.cpu().numpy(), original)
    fov = matched.parent.parent / "mask" / (matched.stem + "_mask.gif") if matched else None
    if fov and not fov.is_file():
        fov = None
    valid = mask(fov) if fov else np.ones(prob.shape, dtype=bool)
    if valid.shape != prob.shape or not valid.any() or not np.isfinite(prob).all():
        raise ValueError("视野或模型输出异常。")
    prob = np.where(valid, prob, 0)
    pred = binary(prob, threshold)
    folder.mkdir(parents=True, exist_ok=True)
    target, gray = folder / "prediction.png", folder / "probability.png"
    Image.fromarray(pred.astype(np.uint8) * 255).save(target)
    Image.fromarray((prob * 255).astype(np.uint8)).save(gray)
    return dict(
        mode=mode,
        prediction_path=str(target),
        probability_path=str(gray),
        input_image=str(matched or "upload"),
        weights_path=str(weights[0][0] if len(weights) == 1 else weights[0][0].parents[1]),
        device=str(device),
        threshold=threshold,
        matched_drive_file=bool(matched),
        predicted_vessel_pixel_percent=float(100 * pred.sum() / valid.sum()),
        fov_mask_applied=bool(fov),
        fov_mask_path=str(fov) if fov else None,
        elapsed_seconds=float(np.median(times[1:] if benchmark else times)),
    )


def compare_modes(data, label, matched, folder):
    rows, pictures = [], []
    for mode in MODES:
        result = predict(data, matched, mode, folder / mode, benchmark=True)
        path = Path(result["prediction_path"])
        row = {
            "模式": mode,
            "推理 ms": round(result["elapsed_seconds"] * 1000, 2),
            "预测占比 %": round(result["predicted_vessel_pixel_percent"], 2),
        }
        picture = path.read_bytes()
        if label:
            metrics = compare_prediction_to_manual(data, path, label, result["fov_mask_path"])
            picture = metrics["error_overlay_png"]
            for key, title in [
                ("dice", "Dice"),
                ("iou", "IoU"),
                ("sensitivity", "灵敏度"),
                ("precision", "精确率"),
                ("fp", "误检"),
                ("fn", "漏检"),
            ]:
                row[title] = round(metrics[key], 4)
            for key, title in (("thin_recall", "细中心线召回"), ("thick_recall", "粗中心线召回")):
                row[title] = round(metrics[key], 4) if metrics[key] is not None else None
        rows.append(row)
        pictures.append(picture)
    return rows, pictures
