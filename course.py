"""Teaching material tied to the frozen experiment records. No training or model access."""

from statistics import mean
from version_library import versions, format_config, metrics_at, scope_name, METRICS

LESSONS = {
    "V1.0": (
        "历史权重复评",
        "用统一的视野与阈值重评早期权重，建立参照。",
        "训练设置缺失，重点观察同一概率图在不同阈值下的取舍。",
    ),
    "B0": (
        "全图 BCE 基线",
        "用全图逐像素损失建立共同起点，固定划分和训练预算。",
        "检查视野边缘的红色误检，再和同种子的 B1 对照。",
    ),
    "B1": (
        "视野内损失",
        "只在有效眼底区域计算 BCE，检验排除黑边的训练信号会怎样改变预测。",
        "对照 B0，看误检减少时是否也漏掉了分支。",
    ),
    "B2": (
        "几何增强",
        "水平翻转和小角度旋转模拟方向变化，同时变换标注以保持位置对齐。",
        "看弯曲分支和交叉点。翻转与旋转同时变化，无法分离各自贡献。",
    ),
    "B3": (
        "光照与对比度",
        "让训练图出现有限的明暗变化，观察模型能否适应不同曝光。",
        "看弱对比细线是否更完整，也要核对暗区误检。",
    ),
    "B4": (
        "BCE 与 Soft Dice",
        "等权组合像素损失与重叠损失，观察整体重合和小目标覆盖能否兼顾。",
        "和 B0 对照召回、精确率及血管边缘，不能只看损失值。",
    ),
    "B5": (
        "Tversky 损失",
        "分别给误检和漏检设置权重，检验偏重误检惩罚后预测是否更保守。",
        "用实际 FP 和 FN 检查假设。损失权重不直接决定最终错误数量。",
    ),
    "B6": (
        "余弦退火",
        "逐渐减小更新步长，检验训练后期更小的步长是否有利于收敛。",
        "观察不同种子的波动，再看 B7 延迟衰减的记录。",
    ),
    "B7": (
        "延迟学习率衰减",
        "前期保留初始步长，后期再退火，检验衰减时机的影响。",
        "还改变了最低学习率，不能把差异完全归因于启动时机。",
    ),
    "B8": (
        "更高输入分辨率",
        "用更大的输入网格减少缩小时的细节损失。插值无法创造原图里没有的信息。",
        "对照 B0 看细线召回和额外片段数。",
    ),
    "B9": (
        "注意力门",
        "让深层上下文调节跳跃连接的浅层特征，检验能否减少背景干扰。",
        "检查红色噪声是否减少，同时观察蓝色细分支。",
    ),
    "B10": (
        "多尺度特征融合",
        "在最高分辨率的跳跃连接组合不同感受野，检验局部纹理和更宽的上下文能否兼顾粗细血管。",
        "先找蓝色的细分支，再核对粗血管两侧有没有红色外扩。与 B0 同种子对照。",
    ),
    "B11": (
        "几何增强与高分辨率",
        "组合方向变化和更大输入网格，检验两项改动能否同时保留收益。",
        "分别对照 B2 与 B8，观察细线覆盖和连通性是否一起变化。",
    ),
    "B12": (
        "配对五折验证",
        "让每张图轮流作为留出样本，在同折比较 B2 和 B11，减少单次划分带来的偶然性。",
        "看各折波动。固定最后一轮，不用留出图挑权重。",
    ),
    "B13": (
        "三模型概率集成",
        "使用同折三个种子的模型，比较先各自评分和先平均概率两种顺序。",
        "分别与单模型均值和种子 123 对照，观察 Dice 与细线召回是否同方向变化。",
    ),
    "B14": (
        "全量训练与推理检查",
        "把全部标注图用于固定轮数训练，保留最终权重，检查未标注图片能否生成掩码。",
        "只核对掩码和训练日志。缺少独立金标，无法用训练损失判断分割精度。",
    ),
}
STEPS = [
    (
        "看懂四幅图",
        "先看原图，再辨认人工金标和预测。叠加图里任选一处红色和一处蓝色，分别说明多画、少画了什么。",
        "B10-42",
        "0.35",
    ),
    (
        "读懂评价指标",
        "用金标和预测分别作分母。找出整体重合与细分支覆盖给出不同印象的地方。",
        "B10-42",
        "0.35",
    ),
    (
        "改变判定阈值",
        "在历史记录中比较 0.35 和 0.40。观察漏检如何变化，检查 AP 是否随阈值改变。",
        "B10-42",
        "0.40",
    ),
    (
        "辨认随机波动",
        "保持版本和阈值相同，比较 42、123、2026。种子改变会影响初始化与打乱顺序。",
        "B10-123",
        "0.35",
    ),
    (
        "拆解训练方案",
        "用 B0 作参照。B2 改增强，B4 改损失，B10 改结构。分清训练总轮数和保存轮次。",
        "B4-42",
        "0.35",
    ),
    (
        "理解集成顺序",
        "比较 B13 单模型得分均值和三模型概率集成。尝试解释先评分与先平均的差异。",
        "B13-ensemble",
        "0.35",
    ),
    (
        "独立读一次实验",
        "读 B11 的设置和结果，用自己的话概括实验动机、观察到的变化和局限。",
        "B11-42",
        "0.35",
    ),
    (
        "设计一次可比的对照",
        "以同一折、同一种子和同一阈值比较 B12 的两个方案。用图像和指标各给一条证据。",
        "B12-B11-42",
        "0.35",
    ),
]
GUIDE = {
    "dice": ("Dice", "预测与金标的重合程度，完全一致为 1。", "2TP / (2TP + FP + FN)"),
    "iou": ("IoU", "两者都画出的部分，占任一方画出的区域的比例。", "TP / (TP + FP + FN)"),
    "sensitivity": ("灵敏度 / 召回率", "真实血管中有多少被找到了。", "TP / (TP + FN)"),
    "precision": ("精确率", "模型画出的血管中有多少确实是血管。", "TP / (TP + FP)"),
    "thin_recall": ("细血管召回", "金标细中心线中被覆盖的点占比。", "距背景 ≤2 像素的骨架点"),
    "thick_recall": ("粗血管召回", "金标粗中心线中被覆盖的点占比。", "距背景 >2 像素的骨架点"),
    "fp": ("误检 FP", "把背景画成血管，叠加图中为红色。", "每张图平均多画的像素数"),
    "fn": ("漏检 FN", "金标标出的血管没有被找到，叠加图中为蓝色。", "每张图平均少画的像素数"),
    "fragments_per_1000": (
        "额外片段",
        "已覆盖的金标中心线被分成了多少额外片段。整支漏掉也可能使它降低。",
        "每千个金标中心线点",
    ),
    "specificity": ("特异度", "背景被正确排除的比例。大量背景会掩盖漏检。", "TN / (TN + FP)"),
    "ap": (
        "平均精度 AP",
        "综合多个召回水平的精确率，反映概率排序能力。",
        "按概率排序，不随单一阈值改变",
    ),
}
COUNTS = {"fp", "fn", "fragments_per_1000"}
MISSING = "现有记录无法支持该结论"


def parameters(r, t):
    params = format_config(r)
    params["评价阈值"] = t
    params["损失函数"] = {
        "BCE full image": "全图二元交叉熵（BCE）",
        "BCE FOV": "视野内二元交叉熵（BCE）",
    }.get(params["损失函数"], params["损失函数"])
    return params


def display(k, v):
    if v is None:
        return "未记录"
    if k in COUNTS:
        return f"{v:,.2f}"
    return f"{v:.5f}" if k in {"dice", "iou", "ap"} else f"{v:.2%}"


def interpret(k, v):
    if v is None:
        return "未记录。不能按 0 解读。"
    if k == "dice":
        return f"距完全重合还差 {1-v:.4f}。粗血管贡献的像素更多，还要检查细线。"
    if k == "iou":
        return f"在两者并集中，平均有 {1-v:.2%} 的区域只被一方标出。"
    if k == "sensitivity":
        return f"平均漏掉 {1-v:.2%} 的真实血管像素。"
    if k == "precision":
        return (
            f"预测为血管的像素中，平均有 {1-v:.2%} 是误检。"
            if v
            else "未见有效的正例精确率，请同时检查是否存在空预测。"
        )
    if k.endswith("_recall"):
        return f"此类中心线平均有 {1-v:.2%} 未被覆盖。"
    if k in ("fp", "fn"):
        return f"每张图平均{'多画' if k=='fp' else '漏掉'} {v:,.1f} 个像素。"
    if k == "specificity":
        return f"平均有 {1-v:.2%} 的背景像素被错画。"
    if k == "ap":
        return "同一份概率图用不同阈值查看时，此值不变。"
    return f"每千个中心线点有 {v:.2f} 个额外片段，需结合漏检判断断裂。"


def log_text(r):
    logs = r.get("log", [])
    if not logs:
        return "未记录"
    field = {"train_bce": "BCE", "train_tversky_loss": "Tversky", "train_combined_loss": "组合损失"}[
        logs[0]["field"]
    ]
    prefix = f"{len(logs)} 份成员训练日志均值" if len(logs) > 1 else "训练日志"
    return f"{prefix} · {field} 从首轮 {mean(x['first'] for x in logs):.5f} 到末轮 {mean(x['last'] for x in logs):.5f}。训练损失不能代替验证分数。"


def findings(r, t):
    s = metrics_at(r, t)
    if not s:
        return f"已完成 {r['predictions']} 张无标注图的推理检查。缺少血管金标，{MISSING}，不能报告独立测试分数。"
    parts = [f"{scope_name(r)}的平均 Dice 为 {s['dice']:.5f}。"]
    if "thick_recall" in s and "thin_recall" in s:
        diff = s["thick_recall"] - s["thin_recall"]
        parts.append(
            f"粗线召回 {s['thick_recall']:.2%}，细线召回 {s['thin_recall']:.2%}，前者比后者{'高' if diff>=0 else '低'} {abs(diff)*100:.2f} 个百分点。"
        )
    parts.append(interpret("sensitivity", s["sensitivity"]) + interpret("precision", s["precision"]))
    return "".join(parts)


def comparable(r, a):
    return r["split"] == a["split"] and r["split"] != "unlabelled"


def differences(a, b):
    u, t = a
    v, l = b
    r, z = versions()[u], versions()[v]
    p, q = parameters(r, t), parameters(z, l)
    changes = {
        k: (p.get(k, "未记录"), q.get(k, "未记录"))
        for k in dict.fromkeys([*p, *q])
        if p.get(k) != q.get(k) and k != "实验时间"
    }
    x, y = metrics_at(r, t), metrics_at(z, l)
    delta = {k: y[k] - x[k] for k in GUIDE if k in x and k in y} if comparable(r, z) else {}
    return changes, delta


def next_point(r, t):
    return next((k for k in sorted(r["scores"], key=float) if float(k) > float(t)), None)


def delta_text(k, v):
    if k in COUNTS:
        return f"{v:+,.2f}"
    if k in ("dice", "iou", "ap"):
        return f"{v:+.5f}"
    return f"{v*100:+.2f} 个百分点"
