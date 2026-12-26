"""Local B15 segmentation modes and aligned comparisons."""
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import streamlit as st

from comparison import compare_prediction_to_manual
from drive_protocol import ROOT, SIZE, input_tensor, restore, mask, binary

MODES = ("原始", "快速", "集成")


def latest_run():
    runs = sorted((ROOT / "models/B14").glob("*/members.json"))
    return runs[-1].parent if runs else None


@st.cache_resource(max_entries=4)
def load_network(path, digest, modified):
    import torch
    from evaluate_drive import make_model, _sha256_file
    if digest and _sha256_file(path) != digest:
        raise ValueError("B14 权重校验失败，请核对训练目录。")
    model = make_model("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def resolve(mode, run):
    import json
    if mode == MODES[0]:
        return SIZE, [(ROOT / "best_metric_model_segmentation2d_dict.pth", None)]
    if run is None:
        raise ValueError("未找到 B14，请先运行 train_final.py。")
    cfg = json.loads((run / "protocol.json").read_text())
    members = json.loads((run / "members.json").read_text())
    if cfg["model_size"] != [592, 592] or [m["seed"] for m in members] != [42, 123, 2026]:
        raise ValueError("B14 配置与预期不符。")
    return (592, 592), [(run / str(m["seed"]) / "final.pth", m["sha256"])
                        for m in members if mode == MODES[2] or m["seed"] == 123]


def predict(data, matched, mode, run, threshold, folder, benchmark=False):
    import torch
    from evaluate_drive import _sync_if_cuda
    size, weights = resolve(mode, run)
    models = [load_network(p, digest, p.stat().st_mtime_ns) for p, digest in weights]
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
    valid = mask(fov) if fov else np.ones(prob.shape, dtype=bool)
    if valid.shape != prob.shape or not valid.any() or not np.isfinite(prob).all():
        raise ValueError("视野或模型输出异常。")
    prob = np.where(valid, prob, 0)
    pred = binary(prob, threshold)
    folder.mkdir(parents=True, exist_ok=True)
    target, gray = folder / "prediction.png", folder / "probability.png"
    Image.fromarray(pred.astype(np.uint8) * 255).save(target)
    Image.fromarray((prob * 255).astype(np.uint8)).save(gray)
    return dict(mode=mode, prediction_path=str(target), probability_path=str(gray),
                input_image=str(matched or "upload"), weights_path=str(weights[0][0] if len(weights)==1 else run),
                device=str(device), threshold=threshold, matched_drive_file=bool(matched),
                predicted_vessel_pixel_percent=float(100 * pred.sum() / valid.sum()),
                fov_mask_applied=bool(fov), fov_mask_path=str(fov) if fov else None,
                elapsed_seconds=float(np.median(times[1:] if benchmark else times)))


def compare_modes(data, label, matched, run, threshold, folder):
    rows, pictures = [], []
    for mode in MODES:
        result = predict(data, matched, mode, run, threshold, folder / mode, benchmark=True)
        path = Path(result["prediction_path"])
        row = {"模式": mode, "推理 ms": round(result["elapsed_seconds"] * 1000, 2),
               "预测占比 %": round(result["predicted_vessel_pixel_percent"], 2)}
        picture = path.read_bytes()
        if label:
            metrics = compare_prediction_to_manual(data, path, label, result["fov_mask_path"])
            picture = metrics["error_overlay_png"]
            for key, title in [("dice","Dice"), ("iou","IoU"), ("sensitivity","灵敏度"),
                               ("precision","精确率"), ("fp","误检"), ("fn","漏检")]:
                row[title] = round(metrics[key], 4)
            from skimage.morphology import skeletonize
            from scipy.ndimage import distance_transform_edt
            gold = np.asarray(Image.open(BytesIO(metrics["manual_mask_png"]))) > 0
            center = skeletonize(gold)
            if result["fov_mask_path"]:
                center = center & mask(result["fov_mask_path"])
            distance = distance_transform_edt(gold)
            pred = np.asarray(Image.open(BytesIO(path.read_bytes()))) > 0
            for title, region in [("细中心线召回", distance <= 2), ("粗中心线召回", distance > 2)]:
                points = center & region
                row[title] = round(float(pred[points].mean()), 4) if points.any() else None
        rows.append(row)
        pictures.append(picture)
    return rows, pictures
