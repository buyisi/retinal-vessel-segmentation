"""Read-only experiment catalog. No access to training code, uploaded files or inference."""

from pathlib import Path
from functools import lru_cache
import json
from statistics import mean

ROOT = Path(__file__).resolve().parent
CATALOG = ROOT / "knowledge/versions.json"
METRICS = {
    "dice": "Dice",
    "iou": "IoU",
    "sensitivity": "灵敏度",
    "precision": "精确率",
    "thin_recall": "细中心线召回",
    "thick_recall": "粗中心线召回",
    "specificity": "特异度",
    "ap": "AP",
    "fp": "平均误检像素",
    "fn": "平均漏检像素",
    "fragments_per_1000": "每千点额外片段",
}
SPLITS = {"holdout": "单次验证", "cv": "内部五折", "unlabelled": "全量训练 · 无金标测试图"}


@lru_cache(maxsize=1)
def versions():
    return json.loads(CATALOG.read_text(encoding="utf8"))


def get_group(tag):
    return [r for r in versions().values() if r["experiment"] == tag]


def scope_name(r):
    return SPLITS[r["split"]]


def metrics_at(record, key="0.35"):
    return record["scores"].get(key, {})


def fmt(n):
    return "未记录" if n is None else f"{n:.5f}"


def row(r, key="0.35"):
    values = metrics_at(r, key)
    return {
        "版本": r["id"],
        "评价范围": scope_name(r),
        "阈值": key,
        **{name: fmt(values.get(k)) for k, name in METRICS.items()},
    }


def mean_scores(group, key):
    entries = [metrics_at(r, key) for r in group]
    return {
        k: mean(item[k] for item in entries)
        for k in METRICS
        if entries and all(k in item for item in entries)
    }


def format_config(r):
    cfg = r["config"]
    seed = r["seed"]
    loss = cfg.get("loss")
    if isinstance(loss, dict):
        loss = (
            f"{loss['bce_weight']} BCE + {loss['dice_weight']} Soft Dice"
            if "bce_weight" in loss
            else f"Tversky · FP {loss['alpha_fp']} / FN {loss['beta_fn']}"
        ) + f" · 平滑项 {loss['smooth']}"
    params = {
        "数据集": r["dataset"],
        "类型": r["kind"],
        "网络": cfg["architecture"],
        "输入尺寸": f"{cfg['size']} × {cfg['size']}",
        "训练种子": " / ".join(seed) if isinstance(seed, list) else seed or "未记录",
        "损失函数": loss or "未记录",
        "优化器": cfg.get("optimizer", "未记录"),
        "训练轮数": str(cfg.get("epochs", "未记录")),
        "批大小": str(cfg.get("batch", "未记录")),
        "保存轮次": str(r["saved_epoch"] or "未记录"),
        "评价阈值": f"{r['threshold']:.2f}",
    }
    if "split_seed" in cfg:
        params["分折种子"] = str(cfg["split_seed"])
    if "selection" in cfg:
        params["选取规则"] = (
            "固定最后一轮" if "fixed" in cfg["selection"] else "验证集平均 Dice 最高的最早轮次"
        )
        params["增强"] = "无随机增强"
        if "geometry" in cfg:
            params["增强"] = (
                f"水平翻转 {cfg['geometry']['horizontal_flip']:.0%}，旋转 ±{cfg['geometry']['degrees']}°"
            )
        if "lighting" in cfg:
            lighting = cfg["lighting"]
            params["增强"] = (
                f"{lighting['probability']:.0%} 调整亮度 {lighting['brightness']} 与对比度 {lighting['contrast']}"
            )
        sched = cfg.get("scheduler")
        params["学习率策略"] = (
            f"前 {sched.get('hold_epochs',0)} 轮保持初值，余弦退火至 {sched['eta_min']}"
            if sched
            else "固定学习率"
        )
    params.update(
        {
            "增强": params.get("增强", "未记录"),
            "预处理": cfg.get("preprocessing", "未记录"),
            "推理方式": cfg.get("inference", "未记录"),
            "概率集成": ("是" if cfg.get("ensemble") else "否") if "ensemble" in cfg else "未记录",
            "实验时间": r.get("run_time") or "未记录",
        }
    )
    return params


def summary(r, key):
    vals = metrics_at(r, key)
    heading = f"{r['id']} · {scope_name(r)} · 阈值 {key}"
    if key not in r["scores"]:
        return f"{heading} 没有保存该阈值的结果。"
    if not vals:
        training = "，".join(f"种子 {s} 为 {fmt(bce)}" for s, bce in r["train_bce"].items())
        return f"{heading}。已保存 {r['predictions']} 张预测掩码。第 {r['saved_epoch']} 轮训练 BCE，{training}。没有血管金标，无法报告独立测试 Dice、IoU 或细粗血管召回。"
    return (
        heading
        + "。"
        + "，".join(f"{name} {fmt(vals[k])}" for k, name in METRICS.items() if k in vals)
        + "。"
    )


def diagnosis(a, b):
    """Describe differences without ranking across splits. Each argument is (record, threshold)."""
    r, k = a
    t, l = b
    if r["id"] == t["id"] and k == l:
        return "两条记录相同，请选择不同的版本或历史阈值进行比较。"
    if r["split"] != t["split"] or r["split"] == "unlabelled":
        return "两组缺少共同的有标注评价范围，不能直接排名或给出性能提升。"
    left, right = metrics_at(r, k), metrics_at(t, l)
    if not left or not right:
        return "缺少同一口径的已保存指标。"
    if r["id"] != t["id"] and k != l:
        return "版本和阈值同时变化，无法把差异单独归因于某一项。"
    diff = "，".join(
        f"{name} {right[m]-left[m]:+.5f}" for m, name in METRICS.items() if m in left and m in right
    )
    notes = []
    if k != l:
        notes.append("同一模型的阈值改变，权重保持不变。")
        if right["sensitivity"] < left["sensitivity"] and right["precision"] > left["precision"]:
            notes.append("后者检出的血管像素中正确比例更高，但漏掉的金标血管比例也更高。")
        elif right["sensitivity"] > left["sensitivity"] and right["precision"] < left["precision"]:
            notes.append("后者覆盖了更多金标血管，但预测为血管的像素中误检比例也更高。")
    elif (
        r["experiment"] == t["experiment"]
        and r["config"] == t["config"]
        and r["seed"] != t["seed"]
        and isinstance(r["seed"], str)
        and isinstance(t["seed"], str)
    ):
        notes.append(
            "同一训练方案使用了不同随机种子。这反映了重复训练的波动，不能据此挑选一个总是最好的种子。"
        )
    if "B13" in (r["experiment"], t["experiment"]):
        notes.append("单模型均值先评分再平均。概率集成先平均三个模型的概率，再用固定阈值评分。")
        if (
            t["id"] == "B13-ensemble"
            and right["dice"] < left["dice"]
            and right["thin_recall"] > left["thin_recall"]
        ):
            notes.append(
                "此处集成的整体 Dice 较低，细中心线召回却更高。评价整体重合与评价细分支覆盖会得到不同结论。"
            )
    if all("thin_recall" in x and "thick_recall" in x for x in (left, right)):
        if left["thin_recall"] < left["thick_recall"] and right["thin_recall"] < right["thick_recall"]:
            notes.append("两组的细中心线召回都低于粗中心线召回，说明细分支上漏掉的中心线点比例更高。")
    return (
        f"按相同评价范围计算，后者减前者为 {diff}。"
        + "".join(notes)
        + "单次差值不能证明改进具有统计显著性。"
    )
