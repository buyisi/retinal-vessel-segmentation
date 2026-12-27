"""Local measurements on archived masks. No inference or image transfer."""

from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, uniform_filter, label
from skimage.morphology import skeletonize
from version_library import ROOT, versions

REGIONS = ("全部视野", "左上", "上方", "右上", "左侧", "中央", "右侧", "左下", "下方", "右下")
GALLERY = ROOT / "outputs/B18_gallery"
DATA = ROOT / "data/DRIVE"
LAYERS = ("叠加", "预测", "误检", "漏检", "细粗覆盖", "弱对比细线")
HINT = "细线按金标骨架距背景 ≤2 像素划分。弱对比细线取整张图细线点中，绿色通道与周围 11×11 有效背景均值之差的绝对值最低四分位（含并列）。这是本页观察方法，不能据此确定漏检原因。"
LEGEND = {
    "叠加": "绿色重合 · 红色误检 · 蓝色漏检",
    "预测": "白色为预测血管",
    "误检": "红色为模型多画的部分",
    "漏检": "蓝色为模型少画的部分",
    "细粗覆盖": "黄色细线命中 · 绿色粗线命中 · 蓝色漏检",
    "弱对比细线": "黄色命中 · 蓝色漏检。划分规则仅用于本页探索。",
}


def _read(path, mode):
    with Image.open(path) as im:
        return np.array(im.convert(mode))


def components(mask):
    return label(mask, structure=np.ones((3, 3), bool))


def measure(image, gold, pred, valid, region):
    center = skeletonize(gold) & valid
    thin = center & (distance_transform_edt(gold) <= 2)
    thick = center & ~thin
    green = image[:, :, 1].astype(float)
    bg = valid & ~gold
    amount = uniform_filter(bg.astype(float), 11, mode="constant")
    level = uniform_filter(green * bg, 11, mode="constant") / np.maximum(amount, 1e-8)
    contrast = np.abs(level - green)
    candidates = thin & (amount > 0.0001)
    low = (
        candidates & (contrast <= np.quantile(contrast[candidates], 0.25))
        if candidates.any()
        else candidates
    )

    def count(x):
        return int(x[region].sum())

    fp = pred & ~gold & valid
    fn = gold & ~pred & valid
    tp = gold & pred & valid
    gt = count(gold & valid)
    p = count(pred & valid)
    stats = dict(
        fp=count(fp),
        fn=count(fn),
        tp=count(tp),
        predicted=p,
        reference=gt,
        dice=2 * count(tp) / (gt + p) if gt + p else None,
    )
    for name, mask in (("thin", thin), ("thick", thick), ("low", low)):
        stats[name] = count(mask)
        stats[name + "_hit"] = count(mask & pred)
    c = center[region]
    covered = c & pred[region]
    ids, _ = components(c)
    _, pieces = components(covered)
    stats["extra"] = int(pieces - np.unique(ids[covered]).size)
    stats["center"] = int(c.sum())
    return stats, {"tp": tp, "fp": fp, "fn": fn, "thin": thin, "thick": thick, "low": low}


def get_path(uid, key):
    r = versions()[uid]
    if key not in r["scores"]:
        raise ValueError("阈值未归档")
    if uid == "B13-single":
        return None
    return ROOT / r["figure"] if r["split"] == "unlabelled" else GALLERY / f"{uid}_{key}.png"


def case(uid, key, region="全部视野"):
    r = versions()[uid]
    name = r["example"]
    d = DATA / ("test" if r["split"] == "unlabelled" else "training")
    paths = [
        d / "images" / (name + ".tif"),
        get_path(uid, key),
        d / "mask" / (name + "_mask.gif"),
        d / "1st_manual" / (name[:2] + "_manual1.gif") if r["split"] != "unlabelled" else None,
        GALLERY / "verified.json" if r["split"] != "unlabelled" else None,
    ]
    try:
        fingerprint = tuple(p.stat().st_mtime_ns if p and p.exists() else None for p in paths)
        return _build(uid, key, region, tuple(paths), fingerprint)
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return dict(pictures={}, stats={}, status="本机图像或核验记录异常，已停用该例。")


@lru_cache(maxsize=12)
def _build(uid, key, area, paths, stamp):
    orig, mask, fov, manual, manifest = paths
    rgb = _read(orig, "RGB") if stamp[0] else None
    pred = (_read(mask, "L") >= 128) if stamp[1] else None
    gold = (_read(manual, "L") >= 128) if stamp[3] else None
    valid = (_read(fov, "L") > 0) if stamp[2] else None
    values = [x for x in (rgb, pred, gold, valid) if x is not None]
    if not values:
        return dict(pictures={}, stats={}, status="缺少本机代表图，仍可阅读归档指标。")
    h, w = values[0].shape[:2]
    if any(v.shape[:2] != (h, w) for v in values):
        raise ValueError("size")
    region = np.s_[:, :]
    if area != REGIONS[0]:
        i, j = divmod(REGIONS.index(area) - 1, 3)
        region = np.s_[i * h // 3 : (i + 1) * h // 3, j * w // 3 : (j + 1) * w // 3]
    pictures = {}

    def save(name, array):
        buffer = BytesIO()
        Image.fromarray(array[region]).save(buffer, format="PNG")
        pictures[name] = buffer.getvalue()

    if rgb is not None:
        save("原图", rgb)
    if gold is not None:
        save("人工金标", gold.astype("uint8") * 255)

    def done(msg, stats=None):
        return dict(pictures=pictures, stats=stats or {}, status=msg)

    if uid == "B13-single":
        return done("三个成员分别计分后取均值，没有一张对应均值的预测图。")
    if pred is None:
        return done("缺少已归档掩码，无法做单图测量。")
    if manual is not None:
        if not stamp[4]:
            return done("缺少代表图核验清单，无法确认掩码。")
        saved = json.loads(manifest.read_text(encoding="utf8"))[mask.name]
        if gold is not None and valid is not None:
            score = (
                2 * (gold & pred & valid).sum() / max(1, (gold & valid).sum() + (pred & valid).sum())
            )
            if abs(saved - score) > 1e-7:
                return done("单图 Dice 与归档不符，已隐藏该预测。")
    save("预测", pred.astype("uint8") * 255)
    if not manual:
        return done("无血管金标，不能判断误检或漏检。", dict(predicted=int(pred[region].sum())))
    if len(values) != 4:
        return done("缺少原图、标注或视野掩膜，无法核对局部差异。")
    stats, masks = measure(rgb, gold, pred, valid, region)
    colors = {"fp": (255, 48, 76), "fn": (40, 132, 255), "tp": (0, 221, 135)}
    for layer, channels in [("叠加", ("fp", "fn", "tp")), ("误检", ("fp",)), ("漏检", ("fn",))]:
        base = rgb.copy()
        for c in channels:
            pts = masks[c]
            base[pts] = 0.2 * rgb[pts] + 0.8 * np.array(colors[c])
        save(layer, base)
    for title, channels in [("细粗覆盖", ("thin", "thick")), ("弱对比细线", ("low",))]:
        base = (rgb * 0.25).astype("uint8")
        for c in channels:
            base[masks[c] & pred] = (0, 221, 135) if c == "thick" else (255, 209, 60)
            base[masks[c] & ~pred] = colors["fn"]
        save(title, base)
    return done("根据已存掩码和金标在本机计算，仅描述所示样本。", stats)


def image_summary(stats):
    if not stats:
        return "未记录"
    if "fp" not in stats:
        return f"预测血管 {stats['predicted']} 像素，无金标。"
    parts = [f"误检 {stats['fp']}，漏检 {stats['fn']} 像素"]
    if stats["dice"] is not None:
        parts.append(f"单图区域 Dice {stats['dice']:.4f}")
    for k, title in [("thin", "细线"), ("thick", "粗线"), ("low", "弱对比细线")]:
        parts.append(f"{title}命中 {stats[k+'_hit']}/{stats[k]} 点" if stats[k] else f"{title}无可评点")
    if stats["center"]:
        parts.append(f"中心线额外片段 {stats['extra']} 个")
    return "，".join(parts) + "。"
