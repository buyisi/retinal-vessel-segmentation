"""Offline, allowlisted exporter of completed experiments. Never called by the web UI."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

from build_knowledge import ROOT, RUNS

OUT = ROOT / "outputs"
DIRS = [OUT / (f"B{i}" if i else "E05") / f"20261226-{stamp}" for i, stamp in enumerate(RUNS)]
SEEDS = ("42", "123", "2026")
FIELDS = (
    "dice",
    "iou",
    "sensitivity",
    "precision",
    "specificity",
    "ap",
    "thin_recall",
    "thick_recall",
    "fp",
    "fn",
    "fragments_per_1000",
)
CONCLUSIONS = [
    "全图 BCE 基线，用相同训练预算与后续单次划分实验比较。",
    "仅在视野内计算 BCE，平均 Dice 高于 B0，灵敏度下降。",
    "几何增强提高了这次划分的平均 Dice。需要结合五折结果判断稳定性。",
    "本次亮度与对比度组合未超过 B0 的平均 Dice。",
    "等权 BCE 与 Soft Dice 的平均 Dice 接近 B0，精确率下降。",
    "本次 Tversky 配置提高了灵敏度，精确率和平均 Dice 下降。",
    "从第一轮退火在本轮预算下种子间波动较大，不能推断退火普遍无效。",
    "延迟衰减比 B6 的平均 Dice 高，仍低于固定学习率的 B0。",
    "更大输入的平均 Dice 高于 B0。插值不会补回新的图像信息。",
    "本次加入空间注意力门未提高平均 Dice。",
    "多尺度融合未超过 B0 的平均 Dice，细中心线也需单独核对。",
    "几何增强配合 592 输入的平均 Dice 超过单独采用两项改动的结果。",
    "同折配对下 B11 平均 Dice 高于 B2。内部验证不能替代独立测试。",
    "平均概率集成优于单模型得分均值，低于种子 123 单独的平均 Dice。",
    "全部 20 张标注图参与训练。仅做无标注推理检查，无法给出独立测试成绩。",
]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def file_ref(path):
    return path.relative_to(ROOT).as_posix()


def checked(path, expected=None):
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if expected is not None and actual != expected:
        raise ValueError(f"Weight mismatch: {file_ref(path)}")
    return {"file": file_ref(path), "sha256": actual}


def scores(row, prefix=""):
    return {k: round(float(row[prefix + k]), 8) for k in FIELDS if prefix + k in row}


def protocol(p, size, name="残差 U-Net"):
    return dict(
        architecture=name,
        size=size,
        epochs=p["epochs"],
        batch=p["batch"],
        optimizer=p["optimizer"],
        loss=p["loss"],
        selection=p["selection"],
        **{k: p[k] for k in ("geometry", "lighting", "scheduler", "split_seed") if k in p},
    )


def split_version(d, tag, seed, p, meta):
    legacy = tag == "V1.0"
    report = read(d / "evaluation_report.json")
    path = ROOT / "best_metric_model_segmentation2d_dict.pth" if legacy else d / "best.pth"
    history = rows(d / "threshold_summary.csv")
    curve = {f'{float(r["threshold"]):.2f}': scores(r, "macro_") for r in history}
    if len(curve) != len(history) or float(report["fixed_threshold"]) != 0.35:
        raise ValueError(tag)
    if not legacy:
        if abs(curve["0.35"]["dice"] - meta["macro_dice"]) > 1e-7:
            raise ValueError((tag, seed))
        ap = next(r["AP"] for r in rows(d.parent / "comparison.csv") if r["model"] == seed)
        for r in curve.values():
            r["ap"] = round(float(ap), 8)
    arch = {"B9": "注意力门残差 U-Net", "B10": "多尺度残差 U-Net"}.get(tag, "残差 U-Net")
    uid = tag if legacy else f"{tag}-{seed}"
    sources = [file_ref(d / "threshold_summary.csv"), file_ref(d / "evaluation_report.json")]
    if not legacy:
        sources.extend(
            file_ref(d.parent / name) for name in ("protocol.json", "comparison.csv", "results.json")
        )
    record = dict(
        id=uid,
        experiment=tag,
        kind="单模型",
        seed=seed,
        split="holdout",
        dataset="DRIVE · 31–40 号图内部验证" if legacy else "DRIVE · 21–30 训练，31–40 验证",
        config=(
            dict(architecture="U-Net", size=512)
            if legacy
            else protocol(p, report["model_size"][0], arch)
        ),
        saved_epoch=meta.get("epoch"),
        weights=[checked(path, report["weights_sha256"])],
        threshold=0.35,
        scores=curve,
        sources=sources,
        conclusion=(
            "历史权重使用统一评价流程重评。训练配置未完整归档。"
            if legacy
            else CONCLUSIONS[int(tag[1:])]
        ),
        example="34_training",
        figure=file_ref(d / Path(report["error_examples"][1]["path"].replace("\\", "/")).name),
    )
    return record


def extend_record(r):
    """Build a portable read-only view. Local image files never enter this document."""
    from datetime import datetime

    tag = r["experiment"]
    config = r["config"]
    r["schema_version"] = 2
    r["run_time"] = (
        None
        if tag == "V1.0"
        else datetime.strptime(DIRS[int(tag[1:])].name, "%Y%m%d-%H%M%S").isoformat(sep=" ")
    )
    r["n_images"] = {"holdout": 10, "cv": 20, "unlabelled": 20}[r["split"]]
    aggregate = r["id"] == "B13-single"
    config["ensemble"] = r["id"].endswith("-ensemble")
    config["preprocessing"] = (
        "历史训练未记录，重评使用 " if tag == "V1.0" else ""
    ) + "RGB · 双三次缩放 · 像素值除以 255"
    config["inference"] = (
        "三份权重等权平均概率"
        if config["ensemble"]
        else "三个成员独立推理后平均分数" if aggregate else "单模型概率"
    ) + " · 双线性还原原尺寸 · 视野内二值化"
    r["sources"].append("drive_protocol.py")
    if tag != "V1.0":
        r["sources"].append("train_baseline.py")
    r["log"] = []
    for item in r["weights"]:
        path = ROOT / Path(item["file"]).parent / "history.csv"
        if tag == "V1.0" or not path.exists():
            continue
        data = rows(path)
        assert len(data) == config["epochs"]
        field = next(
            x for x in ("train_combined_loss", "train_tversky_loss", "train_bce") if x in data[0]
        )
        r["log"].append(
            dict(
                source=file_ref(path),
                field=field,
                first=round(float(data[0][field]), 7),
                last=round(float(data[-1][field]), 7),
            )
        )
    if r["split"] == "holdout":
        per = ROOT / Path(r["sources"][0]).parent / "per_image_metrics.csv"
        r["sources"].append(file_ref(per))
        data = rows(per)
        for key, metrics in r["scores"].items():
            group = [x for x in data if float(x["threshold"]) == float(key)]
            if len(group) != 10 or len(set(x["image_id"] for x in group)) != 10:
                raise ValueError(per)
            for name in ("fp", "fn"):
                metrics[name] = mean(int(x[name]) for x in group)
    if r["split"] == "cv":
        r["sources"].append(file_ref(DIRS[12] / "protocol.json"))
    r["sources"] = list(dict.fromkeys(r["sources"]))


def build():
    records = {}

    def add(record):
        if record["id"] in records:
            raise ValueError(record["id"])
        records[record["id"]] = record

    add(split_version(OUT / "evaluation_v11", "V1.0", None, None, {}))
    for i, d in enumerate(DIRS[:12]):
        p = read(d / "protocol.json")
        for meta in read(d / "results.json"):
            seed = str(meta["seed"])
            add(split_version(d / seed, f"B{i}", seed, p, meta))

    # These files contain matched re-evaluations of the historical checkpoints.
    for i in (8, 9, 10, 11):
        path = DIRS[i] / "thin_centerlines.csv"
        table = rows(path)
        for tag in (["B0", "B10"] if i == 10 else ["B2", "B8", "B11"] if i == 11 else [f"B{i}"]):
            for seed in SEEDS:
                record = records[f"{tag}-{seed}"]
                group = [r for r in table if r["seed"] == seed]
                if len({r["image_id"] for r in group}) != 10:
                    raise ValueError(path)
                for k, suffix in (
                    ("thin_recall", "_recall"),
                    ("thick_recall", "_thick_recall"),
                    ("fragments_per_1000", "_fragments_per_1000"),
                ):
                    col = tag.lower() + suffix
                    if col in group[0]:
                        record["scores"]["0.35"][k] = round(mean(float(r[col]) for r in group), 8)
                record["sources"].append(file_ref(path))

    cv, ens, final = DIRS[12:]
    p = read(cv / "protocol.json")
    for row in rows(cv / "seeds.csv"):
        seed = row["seed"]
        for base, size in p["sizes"].items():
            uid = f"B12-{base}-{seed}"
            add(
                dict(
                    id=uid,
                    experiment="B12",
                    kind=f"{base} 五折单模型",
                    seed=seed,
                    split="cv",
                    dataset="DRIVE · 5 折，每折 16 张训练、4 张留出",
                    config=protocol(p, size[0]),
                    saved_epoch=p["epochs"],
                    threshold=p["threshold"],
                    weights=[checked(cv / f"fold{i}" / seed / base / "final.pth") for i in range(1, 6)],
                    scores={"0.35": scores(row, base + "_")},
                    folds={
                        r["fold"]: scores(r, base + "_")
                        for r in rows(cv / "fold_seed.csv")
                        if r["seed"] == seed
                    },
                    sources=[file_ref(cv / n) for n in ("seeds.csv", "protocol.json", "fold_seed.csv")],
                    conclusion=CONCLUSIONS[12],
                    example="28_training",
                    figure=file_ref(cv / "comparison.png"),
                )
            )
    for method, kind in (("single", "单模型得分均值"), ("ensemble", "三模型概率集成")):
        r = read(ens / "summary.json")
        add(
            dict(
                id="B13-" + method,
                experiment="B13",
                kind=kind,
                seed=list(SEEDS),
                dataset="DRIVE · B12 同折留出图，共 20 张",
                split="cv",
                config=protocol(p, 592),
                saved_epoch=p["epochs"],
                threshold=r["threshold"],
                weights=[m for seed in SEEDS for m in records[f"B12-B11-{seed}"]["weights"]],
                scores={"0.35": scores(r["overall"], method + "_")},
                folds={f["fold"]: scores(f, method + "_") for f in rows(ens / "folds.csv")},
                sources=[file_ref(ens / n) for n in ("summary.json", "protocol.json", "folds.csv")],
                conclusion=CONCLUSIONS[13],
                example="28_training",
                figure=file_ref(ens / "comparison.png"),
            )
        )
    models = ROOT / "models" / "B14" / final.name
    p = read(models / "protocol.json")
    summary = read(final / "summary.json")
    members = {
        str(m["seed"]): checked(models / m["weights"], m["sha256"])
        for m in read(models / "members.json")
    }
    for seed in (*SEEDS, "ensemble"):
        group = list(SEEDS) if seed == "ensemble" else [seed]
        add(
            dict(
                id="B14-" + seed,
                experiment="B14",
                kind="三模型概率集成" if len(group) > 1 else "单模型",
                seed=group if len(group) > 1 else seed,
                split="unlabelled",
                dataset="DRIVE · 21–40 全量训练，01–20 无血管金标",
                saved_epoch=p["epochs"],
                config=protocol(p, p["model_size"][0]),
                threshold=p["threshold"],
                scores={"0.35": {}},
                train_bce={s: summary["training_bce"][s]["final"] for s in group},
                predictions=sum(r["mode"] == seed for r in rows(final / "checks.csv")),
                weights=[members[s] for s in group],
                sources=[
                    file_ref(models / "protocol.json"),
                    file_ref(final / "summary.json"),
                    file_ref(final / "checks.csv"),
                ],
                conclusion=CONCLUSIONS[14],
                example="01_test",
                figure=file_ref(final / seed / "01_test_prediction.png"),
            )
        )
    for r in records.values():
        extend_record(r)
        if not (ROOT / r["figure"]).is_file():
            raise FileNotFoundError(r["figure"])
    dest = ROOT / "knowledge/versions.json"
    dest.write_text(
        "{\n"
        + ",\n".join(
            json.dumps(k)
            + ":"
            + json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            for k, v in records.items()
        )
        + "\n}\n",
        encoding="utf8",
    )
    print(len(records), "records", sum(len(r["scores"]) for r in records.values()), "settings")


if __name__ == "__main__":
    build()
