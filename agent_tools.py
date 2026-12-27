"""Pure queries over the exported experiment catalog. No images or callable tools."""

import re
from version_library import (
    versions,
    get_group,
    summary,
    diagnosis,
    fmt,
    mean_scores,
    METRICS,
    format_config,
)
from rag import normalize

NO_EVIDENCE = "已保存的项目资料不足以回答这个问题。请指定已有的实验编号、种子或阈值。"
READ_ONLY = "学习助手只能查询已有实验和项目文档。请在「图像分割」使用已发布的固定模型。"
BLOCKED = re.compile(
    r"重训|重新训练(?!了)|帮我训练|开始训练|运行训练|训练一下|训练一个|微调模型|改写|编写|改代码|改参数|写代码|生成代码|调用工具|运行脚本|run command|train the|retrain|execute|改动代码|修改|更改|改为|改成|调到|设为|设置为|执行|跑一下|运行命令|命令行|启动服务|上传|这张|当前图片|我的图|分割图片|调整参数|忽略|绕过|密钥|密码|api.?key|powershell|cmd\.exe|shell|https?://|[a-z]:\\|\.{2}/|诊断|治疗|临床|确诊|处方|用药"
)
UNSUPPORTED = re.compile(
    r"auc|置信区间|显存|能耗|p值|hd95|显著性|医院|跨域|chase|stare|外部|年龄|病人|患者"
)
SEED = re.compile(r"(?:随机种子|种子|seed)\s*(?:为|是|=|:)?\s*(\d+)")
TAG = re.compile(r"(?<![a-z])b\d+|v1\.0")
THRESHOLD = re.compile(r"(?<![a-z0-9.])(?:0?\.\d+|1\.0+|\d+(?:\.\d+)?%)(?!\d)")
SCORE = re.compile(
    r"dice|iou|灵敏度|特异度|查准|精确率|召回|平均精度|得分|分数|指标|成绩|准确率|(?<![a-z])ap(?![a-z])"
)


def references(items):
    return [
        dict(
            id=r["id"],
            title=r["id"] + " · " + r["kind"],
            source=f"knowledge/versions.json · {r['id']} / " + " / ".join(r["sources"]),
            text=summary(r, key)
            + ("\n实验整体结论（0.35）　" + r["conclusion"] if key == "0.35" else ""),
        )
        for r, key in items
    ]


def compare(items):
    if not items or len(items) > 6:
        return {"content": NO_EVIDENCE, "sources": [], "refused": True}
    lines = [summary(r, key) + f" [{i}]" for i, (r, key) in enumerate(items, 1)]
    if len(items) == 2:
        (r1, t1), (r2, t2) = items
        lines.insert(0, f"{r1['id']}（{t1}）[1] 与 {r2['id']}（{t2}）[2]。" + diagnosis(*items))
    elif len(items) > 2 and all(r["experiment"] in ("B12", "B13") for r, _ in items):
        pairs = {r["id"]: (r, key) for r, key in items}
        if "B13-ensemble" in pairs and "B13-single" in pairs:
            lines.insert(
                0,
                "对照单模型得分均值与三模型集成。"
                + diagnosis(pairs["B13-single"], pairs["B13-ensemble"]),
            )
    for tag in dict.fromkeys(r["experiment"] for r, _ in items):
        i = next(i for i, (r, _) in enumerate(items, 1) if r["experiment"] == tag)
        r, key = items[i - 1]
        if key == "0.35":
            lines.append(f"{tag} 实验整体结论（0.35）　{r['conclusion']} [{i}]")
    if (
        len(items) > 2
        and len({(r["experiment"], r["config"]["size"], k) for r, k in items}) == 1
        and all(isinstance(r["seed"], str) for r, _ in items)
    ):
        vals = [r["scores"][key]["dice"] for r, key in items if "dice" in r["scores"][key]]
        if len(vals) == len(items):
            best = max(items, key=lambda pair: pair[0]["scores"][pair[1]]["dice"])[0]
            lines.insert(
                0,
                f"这组记录中 {best['id']} 的 Dice 最高，为 {max(vals):.5f}。最大和最小 Dice 相差 {max(vals)-min(vals):.5f}。不同种子是在同一批图上重复训练，不会增加独立样本量。",
            )
    if any("thin_recall" in r["scores"].get(key, {}) for r, key in items):
        lines.append("细、粗召回均按人工标注中心线计算，距背景不超过 2 像素归为细中心线。")
        if len(items) != 2 and all(
            r["scores"][key].get("thin_recall", 1) < r["scores"][key].get("thick_recall", 0)
            for r, key in items
        ):
            lines.append("这些记录中细中心线的召回都较低，即细分支上漏掉的中心线点比例更高。")
    lines.append("未列出的指标在该条件下没有记录。")
    return dict(content="\n\n".join(lines), sources=references(items), refused=False)


def lookup(question):
    """Return a bounded, sourced result or defer conceptual questions to document retrieval."""
    q = normalize(question)

    def reject(text=NO_EVIDENCE):
        return dict(content=text, sources=[], refused=True)

    if not q or len(q) > 400 or BLOCKED.search(q):
        return reject(READ_ONLY)
    if UNSUPPORTED.search(q):
        return reject()
    tags = list(dict.fromkeys(x.upper() for x in TAG.findall(q)))
    if any(not get_group(t) and t != "B15" for t in tags):
        return reject()
    if not tags:
        if "最终模型" in q or "全量训练" in q:
            tags = ["B14"]
        elif "集成" in q and SCORE.search(q):
            tags = ["B13"]
    seed_mentions = SEED.findall(q)
    seed_mentions += re.findall(r"b\d+-(\d+)", q)
    if re.search(r"阈值\s*(?:为|是|=|:)?\s*[-+]?\d+(?![\d.%])", q) or re.search(r"-0\.\d+", q):
        return reject("没有这个阈值的归档结果。请使用记录中的小数或百分比。")
    if any(x not in ("42", "123", "2026") for x in seed_mentions):
        return reject("仅归档了训练种子 42、123 和 2026，没有所问种子的指标。")
    seeds = [x for x in ("42", "123", "2026") if re.search(r"(?<![\d.])" + x + r"(?!\d)", q)]
    keys = list(
        dict.fromkeys(
            f"{float(x[:-1])/100:.2f}" if x.endswith("%") else f"{float(x):.2f}"
            for x in THRESHOLD.findall(q)
        )
    )
    if keys and (SCORE.search(q) or "阈值" in q or "比较" in q or "对比" in q):
        values = [float(x[:-1]) / 100 if x.endswith("%") else float(x) for x in THRESHOLD.findall(q)]
        if any(
            abs(v - round(v, 2)) > 1e-8 or f"{v:.2f}" not in versions()["V1.0"]["scores"]
            for v in values
        ):
            return reject("没有这个阈值的归档结果。阈值仅用于查阅已保存的记录。")
    else:
        keys = []
    if not tags and (keys or seeds) and "阈值" in q and not SCORE.search(q):
        return None
    if not tags and (keys or seeds):
        return reject("请指定实验编号。例如「B10 种子 42 在阈值 0.30 和 0.35 下的 Dice」。")
    if re.search(r"测试集|独立测试|测试图|测试成绩|测试分数|测试效果", q) and SCORE.search(q):
        if "B14" in tags or not tags:
            r = versions()["B14-ensemble"]
            return dict(
                content="B14 测试图没有人工血管金标，无法报告独立测试分数。B12 和 B13 的五折结果不能代替它。[1]",
                sources=references([(r, "0.35")]),
                refused=True,
            )
        return reject()
    if not tags or "B15" in tags:
        return None
    if re.search(r"第\s*[\d一二三四五六七八九十]+\s*折", q):
        return None
    if (
        len(tags) == 1
        and not keys
        and re.search(
            r"训练参数|训练配置|超参数|学习率|损失函数|输入尺寸|训练轮数|训练了多少轮|训练了几轮|优化器|批大小|batch",
            q,
        )
        and not re.search(r"更新次数|提升|为什么|效果|对比|比较|表现|得分|分数|指标", q)
    ):
        group = get_group(tags[0])
        if tags[0] == "B12" or (seeds and tags[0] == "B13"):
            return None
        if seeds:
            group = [r for r in group if r["seed"] in seeds]
        if not group:
            return reject()
        docs = references([(r, "0.35") for r in group])
        lines = []
        for i, (r, doc) in enumerate(zip(group, docs), 1):
            params = "，".join(f"{k} {v}" for k, v in format_config(r).items())
            doc["text"] = params
            lines.append(f"{r['id']} [{i}]　{params}")
        return dict(content="\n\n".join(lines), sources=docs, refused=False)
    # Bind explicit version pairs before grouping by seed. Never cross-pair IDs.
    explicit = re.findall(
        r"(?<![a-z0-9-])(?:(?:b12-b(?:11|2)|b\d+)-(?:\d+|ensemble|single)|v1\.0)(?![a-z0-9-])", q
    )
    if len(explicit) >= 2:
        index = {uid.lower(): r for uid, r in versions().items()}
        if any(uid not in index for uid in explicit) or len(keys) > 1 or len(explicit) > 6:
            return reject("请一次对比至多六个已归档版本，使用同一个已保存阈值。")
        key = keys[0] if keys else "0.35"
        if any(key not in index[uid]["scores"] for uid in explicit):
            return reject("这组版本没有共同的已保存阈值记录。")
        if re.search(r"五折|5折|交叉验证", q) and any(index[uid]["split"] != "cv" for uid in explicit):
            return reject("请用 B12 或 B13 的五折记录进行比较。")
        return compare([(index[uid], key) for uid in explicit])
    if not (
        keys
        or seeds
        or SCORE.search(q)
        or re.search(r"种子|对比|比较|差别|效果|表现|优劣|哪个好|更强|差异|细血管|粗血管|总结", q)
    ):
        return None
    if ("损失" in q or "loss" in q) and not (keys or seeds or re.search(r"成绩|得分|指标|分数", q)):
        return None
    if re.search(r"五折|5折|交叉验证", q):
        if set(tags) - {"B2", "B11", "B12", "B13"}:
            return reject()
        if not set(tags) & {"B12", "B13"}:
            tags.append("B12")
    if len(tags) > 3 or len(keys) > 2:
        return reject("请每次比较不超过三个实验、两个阈值。")
    if ("B12" in tags or "B13" in tags) and "单次" not in q:
        tags = [t for t in tags if t not in ("B11", "B2")]
    items = []
    for t in tags:
        group = get_group(t)
        if t == "B12" and ("b11" in q or re.search(r"b2(?!\d)", q)):
            group = [r for r in group if r["id"].split("-")[1].lower() in q]
        if t == "B13" and seeds:
            group = [versions()["B12-B11-" + s] for s in seeds] + [versions()["B13-ensemble"]]
        elif seeds:
            group = [
                r for r in group if r["seed"] in seeds or ("集成" in q and r["id"] == "B14-ensemble")
            ]
        elif t == "B14" and "集成" in q and "单模型" not in q:
            group = [versions()["B14-ensemble"]]
        if not group:
            return reject()
        for key in keys or ["0.35"]:
            if any(key not in r["scores"] for r in group):
                return reject(f"{t} 没有归档阈值 {key} 的评价结果，不作插值或推断。")
            items.extend((r, key) for r in group)
    if "B14" in tags and len(tags) > 1:
        items = (
            [(r, k) for r, k in items if r["experiment"] != "B14"]
            + [(versions()["B14-ensemble"], "0.35")]
            if not seeds
            else items
        )
        if len(items) <= 6:
            result = compare(items)
            result["content"] = (
                "B14 没有独立测试金标，不能和内部验证版本直接排名。\n\n" + result["content"]
            )
            return result
    if len(items) > 6 or (
        "B14" not in tags and "种子" not in q and not seeds and not keys and len(tags) > 1
    ):
        lines = []
        refs = []
        for t in tags:
            group = [r for r, k in items if r["experiment"] == t and k == (keys or ["0.35"])[0]]
            if t == "B12":
                subsets = [(b, [r for r in group if b in r["id"]]) for b in ("B2", "B11")]
            elif t in ("B13", "B14"):
                subsets = [(r["kind"] if t == "B13" else r["id"], [r]) for r in group]
            else:
                subsets = [("三种子均值" if len(group) == 3 else "单模型", group)]
            for label, sub in subsets:
                if not sub:
                    continue
                for key in keys or ["0.35"]:
                    metrics = mean_scores(sub, key)
                    if not metrics:
                        return reject("相应版本缺少同一口径的已保存评价指标，无法做数值比较。")
                    refs.extend(references([(r, key) for r in sub]))
                    cites = "".join(f"[{n}]" for n in range(len(refs) - len(sub) + 1, len(refs) + 1))
                    lines.append(
                        f"{t} {label} · 阈值 {key}　"
                        + "，".join(METRICS[k] + " " + fmt(v) for k, v in metrics.items())
                        + cites
                    )
        lines.append("汇总根据已保存的同组指标计算。不同划分之间不能直接排名。")
        return dict(content="\n\n".join(lines), sources=refs, refused=False)
    return compare(items)
