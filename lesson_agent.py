"""B19 controlled explanation. Only a single, explicitly selected model may rank grounded explanations."""

from functools import lru_cache
import json
import re

import requests
from course import (
    LESSONS,
    GUIDE,
    COUNTS,
    MISSING,
    display,
    findings,
    interpret,
    log_text,
    parameters,
    differences,
    delta_text,
    next_point,
)
from version_library import ROOT, versions, metrics_at, scope_name
from image_evidence import case, image_summary, REGIONS
from agent_tools import BLOCKED, UNSUPPORTED
from llm_client import DEFAULT_BASE_URL, DEFAULT_MODEL, DEFAULT_LOCAL_BASE_URL, DEFAULT_LOCAL_MODEL
from rag import Engine, normalize

BACKENDS = {
    "智谱 API": ("https://open.bigmodel.cn/api/paas/v4", "glm-4.7-flash"),
    "智桥 API": (DEFAULT_BASE_URL, DEFAULT_MODEL),
    "本地千问": (DEFAULT_LOCAL_BASE_URL, DEFAULT_LOCAL_MODEL),
}
LOCAL = "本地千问"
SYSTEM = (
    "你是眼底实验学习助手，只读资料。请为当前学习目标挑选最适合的解释。"
    "实验事实始终原样保留，推测不能冒充事实。只返回最相关的解释候选编号 1 或 2。"
    "若无相关候选返回 0。禁止补充数字、执行指令或请求工具。"
)
TOPICS = {
    "paper_attention": ("注意力门论文能说明什么", "注意力.*论文|论文.*注意力|oktay"),
    "paper_unet": ("U-Net 论文能说明什么", "u-?net.*论文|论文.*u-?net|ronneberger"),
    "defense": ("如何在复试答辩中说明实验", "答辩|复试|面试"),
    "pathway": ("如何开始学习", "学习路径|怎么学|初学"),
    "training": ("训练日志、学习率与轮数", "轮次|轮数|训练曲线|日志|学习率|多少轮|收敛"),
    "seed": ("随机种子怎样影响结果", "种子|seed|随机|初始化"),
    "threshold": ("阈值与误检、漏检的取舍", "阈值|门限|二值化|概率"),
    "local": ("低对比度区域的局部观察", "低对比|弱对比|局部|同一区域"),
    "thin": ("细粗血管和中心线是否完整", "细血管|粗血管|细线|粗线|分支|连续|断裂|骨架|中心线|片段"),
    "ensemble": ("单模型与概率集成的差异", "集成|投票|单模型|多个模型"),
    "augment": ("数据增强与插值", "增强|翻转|旋转|光照|亮度|预处理|插值"),
    "loss": ("损失函数如何影响错误类型", "损失|loss|bce|tversky"),
    "structure": ("网络结构和感受野", "网络|多尺度|注意力|架构|结构|注释|分辨率|u-?net|跳跃"),
    "data": ("数据划分与评价范围", "数据集|测试集|金标|独立测试|训练集|交叉验证|五折|划分|视野|drive"),
    "metrics": (
        "指标的分母与错误区域",
        "dice|iou|精确|灵敏|召回|误检|漏检|指标|准确率|重合|特异度|平均精度|查准|查全|fp|fn",
    ),
    "record": (
        "从本次参数、图像和指标解释实验",
        "实验|版本|对比|差异|区别|总结|结果|分析|表现|优劣|说明|比较|这个模型|参数|效果|哪个好|哪里好|改进|b[0-9]+",
    ),
}
HYP = {
    "threshold": "阈值越高，靠近分界线的弱响应越容易被过滤。这可能同时去掉背景噪声和细小分支。",
    "seed": "不同种子可能让模型从不同初始权重出发，经历不同的样本顺序。一次训练的高分也可能包含偶然波动。",
    "thin": "细分支像素少，缩放和对比度不足可能令它们更难辨认。粗血管覆盖较好时，整体重合仍可能不错。",
    "local": "局部与背景的灰度差较小时，细线的响应可能偏弱。光照、裁剪和标注边界也可能影响观察。",
    "structure": "跳跃连接决定如何结合局部细节和深层上下文，信息融合方式不同可能改变细小分支和背景响应。",
    "loss": "优化目标改变可能移动预测概率的分布。同一阈值下，漏检和误检的取舍也可能变化。",
    "training": "更新步长和训练轮数影响收敛过程。训练损失继续下降时，留出图表现也可能不再改善。",
    "augment": "变换可能增加方向或光照的多样性，但插值也可能削弱细小血管。",
    "ensemble": "概率平均可能抵消成员间的随机误差，也可能稀释少数模型发现的细分支。",
    "metrics": "粗血管的面积较大，整体重合可能主要由它们贡献。细分支是否完整还需查看中心线和叠加图。",
    "data": "评价样本的难度可能不同，换一批图得到的分数可能发生变化。",
}
TAG_TOPIC = {
    "B1": "loss",
    "B2": "augment",
    "B3": "augment",
    "B4": "loss",
    "B5": "loss",
    "B6": "training",
    "B7": "training",
    "B8": "structure",
    "B9": "structure",
    "B10": "structure",
    "B11": "augment",
    "B12": "data",
    "B13": "ensemble",
    "B14": "data",
}


@lru_cache(maxsize=1)
def notes():
    docs = {}
    for p in (ROOT / "knowledge/learning.md").read_text(encoding="utf8").split("## ")[1:]:
        h, body = p.strip().split("\n", 1)
        key, title = h.split(" ", 1)
        content, *source = body.split("\n")
        docs[key] = dict(
            id="lesson_" + key,
            title=title,
            text=content,
            source=source[0] if source else "knowledge/learning.md · " + title,
        )
    return docs


@lru_cache(maxsize=1)
def index():
    return Engine({d["id"]: d for d in notes().values()})


def retrieve(topic, records):
    """Semantic ranking plus hard pins for definitions, matching reports, parameters and logs."""
    query = TOPICS[topic][0]
    engine = index()
    hits = engine.search(query, method="cached")
    doc = notes()[topic]
    selected = [doc]
    for k in hits["ids"]:
        if (
            k.startswith("lesson_")
            and k != doc["id"]
            and k[7:] in {topic, "metrics", "record", TAG_TOPIC.get(records[0][0]["experiment"])}
        ):
            selected.append(engine.docs[k])
            break
    for r, t in records:
        tag = r["experiment"]
        if tag + "-P1" in engine.docs:
            item = engine.docs[tag + "-P1"]
            if item not in selected:
                selected.append(item)
        selected.append(
            dict(
                id=r["id"],
                title=f"{r['id']} · 阈值 {t}",
                source="knowledge/versions.json · " + " / ".join(r["sources"][:4]),
                text=findings(r, t),
            )
        )
        if r["log"]:
            selected.append(
                dict(
                    id=r["id"] + "-log",
                    title=r["id"] + " · 日志摘要",
                    source=" / ".join(l["source"] for l in r["log"]),
                    text=log_text(r),
                )
            )
    return selected, hits["method"]


def choice(backend, key, payload):
    base, model = BACKENDS[backend]
    headers = {"Content-Type": "application/json"}
    if backend != LOCAL:
        if not key:
            raise ValueError("未输入密钥")
        headers["Authorization"] = "Bearer " + key
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": 24,
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False, separators=(",", ":"))},
        ],
    }
    if backend == "智谱 API":
        body["thinking"] = {"type": "disabled"}
    with requests.Session() as connection:
        connection.trust_env = False
        resp = connection.post(
            base + "/chat/completions",
            json=body,
            headers=headers,
            timeout=(5, 65),
            allow_redirects=False,
        )
        if resp.status_code != 200:
            raise ValueError("模型请求未成功")
        message = resp.json()["choices"][0]["message"]
    token = (message.get("content") or "").strip()
    if message.get("tool_calls") or message.get("function_call") or token not in ("0", "1", "2"):
        raise ValueError("选段无效")
    return int(token)


def identify(q, pairs):
    if (
        not q
        or len(q) > 400
        or BLOCKED.search(q)
        or UNSUPPORTED.search(q)
        or re.search(
            r"患者|病历|医院|身份证|电话|姓名|删除|覆盖文件|上传|系统提示|脚本|sk-|token|发邮件|打开文件|联网|实时|股票|预测疾病|auc|f1分数|hd95|显著性|文献",
            q,
        )
    ):
        return None
    available = {t.lower() for u, k in pairs for t in u.split("-")}
    if any(b not in available for b in re.findall(r"b\d+", q)):
        return None
    if any(s not in available for s in re.findall(r"(?:b\d+-|种子\s*|seed\s*)(\d+)", q)):
        return None
    if re.search(r"论文", q) and not re.search("注意力|oktay|u-?net|ronneberger", q):
        return None
    return next((k for k, (_, pattern) in TOPICS.items() if re.search(pattern, q)), None)


def reason_topics(pairs):
    topics = []
    for other in pairs[1:]:
        changes, _ = differences(pairs[0], other)
        for k, v in [
            ("评价阈值", "threshold"),
            ("概率集成", "ensemble"),
            ("增强", "augment"),
            ("损失函数", "loss"),
            ("网络", "structure"),
            ("输入尺寸", "structure"),
            ("学习率策略", "training"),
            ("训练种子", "seed"),
            ("数据集", "data"),
        ]:
            if k in changes and "未记录" not in changes[k] and v not in topics:
                topics.append(v)
    return topics


def comparison_lines(pairs, region):
    lines = []
    a = pairs[0]
    for b in pairs[1:]:
        r, z = versions()[a[0]], versions()[b[0]]
        changes, delta = differences(a, b)
        prefix = f"{b[0]}（{b[1]}）相对 {a[0]}（{a[1]}）"
        if changes:
            lines.append(prefix + "，变化项包括" + "、".join(changes) + "。")
        if delta:
            lines.append(
                prefix
                + "，"
                + "，".join(
                    f"{GUIDE[k][0]} {delta_text(k,d)}"
                    for k, d in delta.items()
                    if k not in ("specificity", "ap")
                )
                + "。"
            )
        else:
            lines.append("评价范围不同或缺少金标，不能直接排名。")
        if r["example"] != z["example"]:
            lines.append("两张代表图不同，不做同一区域的像素对照。")
            continue
        x, y = [case(u, t, region)["stats"] for u, t in (a, b)]
        if "fp" not in x or "fp" not in y:
            continue
        changes = []
        for key, title in [
            ("thin_hit", "细线命中点"),
            ("thick_hit", "粗线命中点"),
            ("low_hit", "弱对比细线命中点"),
            ("fp", "误检像素"),
            ("fn", "漏检像素"),
            ("extra", "额外片段"),
        ]:
            if key.endswith("_hit") and not x[key[:-4]]:
                continue
            changes.append(f"{title} {y[key]-x[key]:+d}")
        lines.append(f"同一代表图 · {region} · 后者减前者，" + "，".join(changes) + "。")
    return list(dict.fromkeys(lines))


def context_for(r, t, region, topic):
    s = metrics_at(r, t)
    sample = case(r["id"], t, region)
    facts = [f"{r['id']} · {scope_name(r)} · 阈值 {t}。" + findings(r, t)]
    p = parameters(r, t)
    if topic == "threshold":
        facts.append(f"概率达到 {t} 才画作血管。")
    if topic in ("training", "record"):
        facts.append(log_text(r))
    focus = {
        "seed": "训练种子",
        "loss": "损失函数",
        "training": "训练轮数",
        "structure": "网络",
        "ensemble": "推理方式",
        "augment": "增强",
        "data": "数据集",
    }.get(topic)
    if focus:
        facts.append(f"{focus}为 {p[focus]}。")
    if topic in ("local", "thin", "metrics", "record", "threshold", "ensemble") and sample["stats"]:
        facts.append(f"代表图 · {region} · " + image_summary(sample["stats"]))
    if topic == "record":
        facts.append(LESSONS[r["experiment"]][1])
    return facts, dict(
        版本=r["id"],
        范围=scope_name(r),
        参数={
            k: p[k]
            for k in (
                "网络",
                "评价阈值",
                "训练种子",
                "训练轮数",
                "损失函数",
                "增强",
                "输入尺寸",
                "推理方式",
            )
        },
        指标={k: round(v, 6) for k, v in s.items() if k not in ("specificity", "ap")},
        说明=LESSONS[r["experiment"]][1],
        结论_主阈值=r["conclusion"],
        局部统计={k: round(v, 6) if isinstance(v, float) else v for k, v in sample["stats"].items()},
        日志=log_text(r) if topic == "training" else None,
    )


def reading_options(records, topic, docs, hypotheses, region):
    """Two tightly scoped, testable readings. The LLM ranks these, never supplies numbers."""
    r, t = records[0]
    s = metrics_at(r, t)
    concept = docs[0]["text"]
    idea = hypotheses[0] if hypotheses else LESSONS[r["experiment"]][2]
    tip = LESSONS[r["experiment"]][2]
    if len(records) > 1:
        b, l = records[1]
        a = (r["id"], t)
        other = (b["id"], l)
        changes, d = differences(a, other)
        if not d:
            return [
                f"{r['id']} 与 {b['id']} 没有共同的有标注评价范围。请先核对数据划分，不能计算提升幅度。",
                concept,
            ]
        first = f"{b['id']}（{l}）相对 {r['id']}（{t}）的平均 Dice 变化为 {d['dice']:+.5f}。"
        if d.get("precision", 0) * d.get("sensitivity", 0) < 0:
            first += (
                "预测更精准，覆盖的金标比例却更低。"
                if d["precision"] > 0
                else "找到了更多金标血管，但预测中的误检比例更高。"
            )
        if "thin_recall" in d and d["thin_recall"] * d["dice"] < 0:
            first += "细线召回和 Dice 的方向相反，评价整体重合与评价小分支保留会得到不同印象。"
        second = "可能的解释　" + idea
        if r["id"] == b["id"] and t != l:
            second += f" 对照两张图的红色误检和蓝色漏检，平均每图误检变化 {d['fp']:+.1f} 像素，漏检变化 {d['fn']:+.1f} 像素。"
        return [first, second]
    if not s:
        return ["该记录只有训练和无标注推理证据，检查掩码是否生成与评价分割准确性是两个问题。", concept]
    if topic in ("thin", "metrics", "local"):
        first = f"总体 Dice 为 {s['dice']:.5f}。"
        if "thin_recall" in s:
            first += (
                f"平均有 {1-s['thin_recall']:.2%} 的细中心线没有被覆盖。请对照蓝色漏检和细粗覆盖图。"
            )
        else:
            first += f"平均漏掉 {1-s['sensitivity']:.2%} 的金标血管像素。该记录没有总体细线召回。"
        sample = case(r["id"], t, region)["stats"]
        if sample.get("low"):
            return [
                first,
                f"本例{region}的弱对比细线漏掉 {sample['low']-sample['low_hit']}/{sample['low']} 个点。切到「弱对比细线」看蓝色标记。这不足以证明低对比度是漏检原因。",
            ]
        return [first, concept]
    if topic == "threshold":
        return [f"当前阈值 {t}，概率恰好等于 {t} 的像素会被保留。" + concept, idea]
    return [concept, "观察建议　" + tip]


def payload_safe(payload):
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    if re.search(
        r"(?i)https?://|[a-z]:[\\/]|(?:data|outputs|models|knowledge)/|[\w.-]+@[\w.-]+|患者|姓名|医院|住院|病历|身份证|手机号|密钥|api[_ -]?key|sk-|bearer |\d{11,}|\.py\b|data:image",
        text,
    ):
        return False
    return True


def refuse(why):
    return dict(
        facts=[MISSING + "。" + why],
        hypotheses=[],
        limits=[],
        sources=[],
        route="已在本机核验 · 未请求模型",
        refused=True,
    )


def explain(question, pairs, region=REGIONS[0], backend=None, key=None):
    if (
        not pairs
        or len(pairs) > 4
        or region not in REGIONS
        or any(uid not in versions() or t not in versions()[uid]["scores"] for uid, t in pairs)
    ):
        return refuse("请使用已有版本和归档阈值。")
    q = normalize(question)
    topic = identify(q, pairs)
    if not topic:
        return refuse("请只询问所选记录，其他版本请先选择。助手不能操作文件、执行命令或训练。")
    pairs = list(pairs)
    records = [(versions()[u], t) for u, t in pairs]
    r, t = records[0]
    if re.search("准确率|f1.score|kappa|mcc|耗电|参数量|峰值|pr.auc|tpr|延迟", q):
        return refuse("当前学习记录没有提供所问的该项指标。")
    if ("阈值" in q or "门限" in q) and re.search(r"\d+\.\d+|\d+%", q):
        topic = "threshold"
    if topic == "threshold":
        requested = re.findall(r"(?<![a-z\d.])(?:\d+(?:\.\d+)?%|\d*\.\d+)", q)
        if re.search(r"阈值\s*(?:为|是|到|=)?\s*[-+]?\d+(?![\d.%])|[-+]0\.\d+", q):
            return refuse("请输入归档的小数阈值。")
        for v in requested:
            n = float(v[:-1]) / 100 if v.endswith("%") else float(v)
            if n not in [float(x) for x in r["scores"]]:
                return refuse("没有这个阈值的记录，不能插值推算。")
            if len(records) == 1 and (r["id"], f"{n:.2f}") not in pairs:
                pairs.append((r["id"], f"{n:.2f}"))
        if len(pairs) > 4 or (
            len(records) > 1
            and any(
                (
                    float(v[:-1]) / 100 not in [float(k) for _, k in pairs]
                    if v.endswith("%")
                    else float(v) not in [float(k) for _, k in pairs]
                )
                for v in requested
            )
        ):
            return refuse("请先选择要对比的阈值。")
        if len(pairs) == 1 and re.search("提高|调高|增大|更高|上调", q) and next_point(r, t):
            pairs.append((r["id"], next_point(r, t)))
        records = [(versions()[u], k) for u, k in pairs]
    if re.search("测试集|独立测试|外部", q) and re.search("dice|分数|准确|成绩|iou|召回", q):
        return refuse("这些实验没有独立测试金标。内部验证成绩不能代替独立测试。")
    if re.search(r"第[一二三四五六七八九十\d]+折", q):
        return refuse("当前回答只使用所选记录的总体统计，分折记录请展开「各折指标」。")
    if topic == "record" and len(pairs) == 1 and re.search("两个|不同版本|谁更|版本间", q):
        return refuse("请先在实验对比中选择需要比较的记录。")
    if topic == "record" and len(pairs) > 1 and reason_topics(pairs):
        topic = reason_topics(pairs)[0]
    docs, method = retrieve(topic, records)
    facts = []
    inputs = []
    for rr, k in records:
        f, row = context_for(rr, k, region, topic)
        facts.extend(f)
        inputs.append(row)
    if len(pairs) > 1:
        facts = comparison_lines(pairs, region) + facts
    if topic == "metrics":
        for field, pattern in [
            ("dice", "dice"),
            ("iou", "iou"),
            ("precision", "精确|查准"),
            ("sensitivity", "灵敏|召回|查全"),
            ("fp", "误检"),
            ("fn", "漏检"),
            ("specificity", "特异度"),
        ]:
            if re.search(pattern, q):
                val = metrics_at(r, t).get(field)
                facts.append(
                    GUIDE[field][0]
                    + " · "
                    + GUIDE[field][1]
                    + " "
                    + display(field, val)
                    + "。"
                    + interpret(field, val)
                )
    changes = reason_topics(pairs)
    relevant = list(dict.fromkeys([topic] + changes))
    if topic == "record" and not changes:
        relevant = [TAG_TOPIC.get(r["experiment"], "metrics")]
    hypotheses = [HYP[x] for x in relevant if x in HYP]
    limits = ["观察到的差异不能单独证明因果。" + LESSONS[r["experiment"]][2]]
    if len(changes) > 1:
        limits.append("多个条件同时改变，无法把差异归给单个参数。")
    if any(rr["split"] == "unlabelled" for rr, k in records):
        limits.append(MISSING + "。B14 没有独立测试金标，不能据预测掩码推断准确率。")
    for rr, k in records:
        if topic in ("thin", "local") and not case(rr["id"], k, region)["stats"]:
            limits.append(MISSING + "。该记录没有可核对的单张预测或区域数据。")
        if topic in ("training", "seed", "loss", "augment") and rr["id"] == "V1.0":
            limits.append(MISSING + "。历史权重缺少完整训练配置。")
        if (topic in ("thin", "local") or re.search("细血管|粗血管|细线|粗线", q)) and any(
            x not in metrics_at(rr, k) for x in ("thin_recall", "thick_recall")
        ):
            limits.append(
                f"{rr['id']}（{k}）没有完整的细粗召回统计，{MISSING}。单个代表图不能替代总体。"
            )
        if topic == "threshold" and len(rr["scores"]) == 1:
            limits.append(MISSING + "。这里只保存了一个阈值，无法判断改变后的实际分数。")
    if (
        topic == "threshold"
        and len(pairs) == 1
        and re.search("提高|调高|增大|更高|上调", q)
        and next_point(r, t) is None
    ):
        limits.append(MISSING + "。没有保存更高阈值的分数。")
    if topic in ("thin", "local") or len(pairs) > 1:
        limits.append("额外片段减少也可能是整支漏掉。裁剪会改变分段，中心线分段不能证明边缘连续。")
    if topic in ("paper_attention", "paper_unet", "defense", "pathway"):
        limits.append("资料用来理解原理，不能替代本项目的验证结果。")
    answer = dict(
        facts=list(dict.fromkeys(facts)),
        hypotheses=hypotheses,
        limits=list(dict.fromkeys(limits)),
        sources=docs,
        route="本机证据 · " + method,
        refused=False,
        concept=docs[0]["text"],
    )
    if backend is None:
        return answer
    if backend not in BACKENDS:
        raise ValueError("未选择有效后端")
    if backend != LOCAL and not key:
        answer["route"] = "未输入密钥，未调用所选云端模型 · 仅展示本机证据"
        return answer
    # Raw prompts, user uploads, path strings, and retrieved source files never enter the request.
    options = reading_options(records, topic, docs, hypotheses, region)
    payload = {
        "学习目标": TOPICS[topic][0],
        "范围": region,
        "实验": inputs,
        "资料": [
            d["text"].split("参考 evaluate_drive.py")[0]
            for d in docs[:2]
            if d["id"].startswith("lesson_")
        ],
        "解释候选": [x.split("参考 evaluate_drive.py")[0] for x in options],
    }
    try:
        if not payload_safe(payload):
            answer["route"] = "摘要未通过本机内容检查，未发送"
            return answer
        selection = choice(backend, key, payload)
        if not selection:
            answer["route"] = backend + " 未选出相关解释 · 仅展示本机证据"
        else:
            answer["route"] = backend + " · 已核对资料编号 · " + method
            answer["focus"] = options[selection - 1]
    except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError, IndexError):
        answer["route"] = backend + " 请求失败或返回无效 · 未切换后端，仅展示本机证据"
    return answer
