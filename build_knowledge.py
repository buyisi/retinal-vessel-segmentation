"""Build a portable, allowlisted snapshot. No uploads, images, keys or arbitrary files."""

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KNOWLEDGE = ROOT / "knowledge"
RUNS = [
    "161942",
    "162915",
    "164324",
    "165505",
    "170343",
    "170822",
    "172045",
    "175003",
    "175626",
    "180846",
    "181434",
    "182003",
    "182601",
    "185904",
    "191653",
]
METRICS = {
    "dice": "Dice",
    "iou": "IoU",
    "sensitivity": "灵敏度",
    "precision": "精确率",
    "specificity": "特异度",
    "ap": "AP",
}


def metrics(row, prefix=""):
    return "，".join(f"{label} {float(row[prefix + k]):.5f}" for k, label in METRICS.items())


def build():
    docs = []
    readme = (ROOT / "README.md").read_text(encoding="utf8")
    sections = dict(re.findall(r"^### (B[0-9]+) ([^\n]+)", readme, re.M))

    def add(key, title, source, text):
        docs.append(dict(id=key, title=title, source=source, text=text.strip()))

    for i, stamp in enumerate(RUNS):
        tag = f"B{i}"
        d = ROOT / "outputs" / (tag if i else "E05") / ("20261226-" + stamp)
        if not d.is_dir():
            raise FileNotFoundError(
                f"缺少原始实验目录 {d.name}，使用仓库自带的知识快照即可，无需重建。"
            )
        source = d.relative_to(ROOT).as_posix()
        if i < 12:
            with (d / "comparison.csv").open(encoding="utf-8-sig") as f:
                table = list(csv.DictReader(f))
            means = next(r for r in table if r["model"] == "mean")
            means["ap"] = means["AP"]
            seed_scores = "，".join(
                f'{r["model"]} 为 {float(r["dice"]):.5f}' for r in table if r["model"].isdigit()
            )
            title = sections[tag].split("·")[-1].strip() if i else "原始残差 U-Net 基线"
            add(
                tag,
                tag + " " + title,
                source + "/comparison.csv",
                f"单次划分，10 张验证图，阈值 0.35。三个种子均值：{metrics(means)}。各种子 Dice：{seed_scores}。",
            )
        else:
            summary = json.loads((d / "summary.json").read_text())
            if i in (12, 13):
                labels = (
                    [("B2", "B2_"), ("B11", "B11_")]
                    if i == 12
                    else [("单模型均值", "single_"), ("集成", "ensemble_")]
                )

                def describe(row):
                    return "。".join(name + "：" + metrics(row, prefix) for name, prefix in labels)

                note = (
                    f"B11 在 {summary['images_won']}/20 张图上超过 B2。"
                    if i == 12
                    else f"种子 123 单独的平均 Dice 为 {summary['overall']['seed_123_dice']:.5f}，高于集成。"
                )
                add(
                    tag,
                    tag + " " + sections[tag],
                    source + "/summary.json",
                    "五折交叉验证，20 张留出图，阈值 0.35。"
                    + describe(summary["overall"])
                    + "。"
                    + note,
                )
                with (d / "folds.csv").open(encoding="utf-8-sig") as f:
                    for row in csv.DictReader(f):
                        fold = row["fold"]
                        add(
                            tag + "-F" + fold,
                            f"{tag} 五折交叉验证 第{fold}折",
                            source + "/folds.csv",
                            f"第{fold}折，4 张留出图，阈值 0.35。" + describe(row) + "。",
                        )
            else:
                losses = "，".join(
                    f"{s} 为 {v['final']:.5f}" for s, v in summary["training_bce"].items()
                )
                add(
                    tag,
                    "B14 全量训练与推理检查",
                    source + "/summary.json",
                    f"20 张标注图全部参与训练。第 200 轮训练 BCE：{losses}。生成 {summary['predictions']} 张掩膜。"
                    "测试图没有血管金标，无法报告 B14 独立测试 Dice。",
                )
    for i in range(16):
        tag = f"B{i}"
        section = readme.split("### " + tag + " ", 1)[1].split("\n### ", 1)[0]
        body = re.sub(r"\n\n```text\n(.*?)\n```", r"\n\1", section, flags=re.S)
        body = re.sub(r"```.*?```", "", body, flags=re.S)
        body = body.replace("以下目录中的 ID 替换为对应运行目录名。", "")
        paragraphs = [
            p.strip()
            for p in body.split("\n\n")[1:]
            if p.strip()
            and not p.startswith("|")
            and "命令" not in p
            and "_ID" not in p
            and "outputs/" not in p
        ]
        for n, text in enumerate(paragraphs, 1):
            add(f"{tag}-P{n}", tag + " " + sections[tag], "README.md § " + tag, text)
    if len(set(d["id"] for d in docs)) != len(docs):
        raise ValueError("Duplicate source ID")
    KNOWLEDGE.mkdir(exist_ok=True)
    (KNOWLEDGE / "experiments.json").write_text(
        json.dumps(docs, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(len(docs), "experiment passages")


if __name__ == "__main__":
    build()
