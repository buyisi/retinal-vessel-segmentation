"""Display only archived results. No inference or training imports."""

from html import escape
import json
import streamlit as st

from version_library import (
    ROOT,
    versions,
    METRICS,
    row,
    fmt,
    scope_name,
    metrics_at,
    format_config,
    diagnosis,
    get_group,
    mean_scores,
)


def open_comparison(choices):
    st.session_state.workspace = "学习助手"
    st.session_state.pending_pairs = choices


def select_version(uid):
    st.session_state.workspace = "模型版本"
    st.session_state.open_version = uid


def render_picture(record, key):
    uid = record["id"]
    gallery = ROOT / "outputs/B18_gallery"
    name = record["example"]
    if uid == "B13-single":
        st.caption("该记录对三个单模型分别评分后取平均。以下是同一张留出图的三个成员预测。")
        paths = [gallery / f"B12-B11-{s}_0.35.png" for s in record["seed"]]
        if all(p.is_file() for p in paths):
            for col, path, seed in zip(st.columns(3), paths, record["seed"]):
                col.image(str(path), caption=f"种子 {seed}", width="stretch")
            return
    elif record["split"] == "unlabelled":
        path = ROOT / record["figure"]
        if path.is_file():
            st.image(str(path), caption=f"{name} · 已保存的推理掩码，无人工金标", width=310)
            return
    else:
        path = gallery / f"{uid}_{key}.png"
        manifest = gallery / "verified.json"
        if path.is_file() and manifest.is_file():
            dice = json.loads(manifest.read_text(encoding="utf8")).get(path.name)
            if dice is not None:
                st.image(str(path), width=310, caption=f"{name} · 阈值 {key} · 单图 Dice {dice:.4f}")
                st.caption("从已冻结的权重离线复现，单图 Dice 已核对。表格报告多图统计。")
                return
    st.caption("此设备没有配套代表图。图像留在项目本机，仍可查阅以下记录。")


def version_page():
    catalog = versions()
    st.subheader("模型版本")
    st.caption("按版本查看已保存的权重、训练配置和评价范围。查询历史阈值不会改变当前模型。")
    ids = list(reversed(catalog))
    if "open_version" in st.session_state:
        st.session_state.catalog_id = st.session_state.pop("open_version")
    st.session_state.setdefault("catalog_id", "B14-123")
    uid = st.selectbox(
        "版本编号",
        ids,
        key="catalog_id",
        format_func=lambda x: f"{x}　{catalog[x]['kind']} · {scope_name(catalog[x])}",
    )
    record = catalog[uid]
    keys = list(record["scores"])
    state_key = f"version_key_{uid}"
    st.session_state.setdefault(state_key, "0.35")
    key = st.selectbox("查看已有阈值记录", keys, key=state_key, disabled=len(keys) == 1)
    first, second = st.columns([1.05, 1])
    with first, st.container(key="record"):
        st.markdown("**训练配置与主实验阈值**")
        fields = "".join(
            f"<div><dt>{escape(k)}</dt><dd>{escape(str(v))}</dd></div>"
            for k, v in format_config(record).items()
        )
        st.html('<dl class="version-fields">' + fields + "</dl>")
    with second, st.container(key="example"):
        st.markdown("**代表性结果**")
        render_picture(record, key)
    scores = metrics_at(record, key)
    if scores:
        st.markdown(f"**已保存的指标 · {scope_name(record)} · 查阅阈值 {key}**")
        fields = "".join(
            f"<div><small>{label}</small><strong>{fmt(scores.get(m))}</strong></div>"
            for m, label in METRICS.items()
        )
        st.html('<section class="figure-stats">' + fields + "</section>")
        if "thin_recall" in scores:
            st.caption("细、粗中心线按到背景的距离 ≤2 像素和 >2 像素划分。")
    else:
        st.warning("训练用完全部 20 张标注图。测试图无血管金标，无法计算独立测试 Dice、IoU 或召回率。")
        st.dataframe(
            [{"种子": s, "第 200 轮训练 BCE": fmt(v)} for s, v in record["train_bce"].items()],
            hide_index=True,
        )
        st.caption(f"此版本保存了 {record['predictions']} 张无标注测试预测。训练损失不能代替测试指标。")
    if record.get("folds"):
        with st.expander("查看各折指标"):
            st.dataframe(
                [
                    {"折号": n, **{METRICS[m]: fmt(v) for m, v in items.items()}}
                    for n, items in record["folds"].items()
                ],
                hide_index=True,
                width="stretch",
            )
    st.info("原实验结论（固定阈值 0.35）　" + record["conclusion"])
    with st.expander("查看来源与权重校验值"):
        st.text("\n".join(record["sources"]))
        st.dataframe(record["weights"], hide_index=True, width="stretch")
    st.button(
        "让助手总结该记录", on_click=open_comparison, args=([(uid, key)],), key="describe_selected"
    )


def experiments_page():
    catalog = versions()
    st.subheader("实验记录")
    st.caption("从已有记录中选一个问题。每个结果都关联评价范围和来源，缺失值不会补成零。")
    view = st.radio(
        "对比主题",
        ["实验总览", "随机种子", "阈值变化", "单模型与集成", "版本对比"],
        horizontal=True,
        label_visibility="collapsed",
        key="experiment_view",
    )
    if view == "实验总览":
        rows = []
        for i in range(12):
            name = f"B{i}"
            group = get_group(name)
            avg = mean_scores(group, "0.35")
            rows.append(
                {
                    "实验": name,
                    "平均 Dice": fmt(avg.get("dice")),
                    "细中心线召回": fmt(avg.get("thin_recall")),
                    "粗中心线召回": fmt(avg.get("thick_recall")),
                    "实验结论": group[0]["conclusion"],
                }
            )
        st.markdown("**单次划分 · 10 张验证图 · 三种子均值 · 0.35**")
        st.dataframe(
            rows,
            hide_index=True,
            width="stretch",
            height=460,
            column_config={"实验结论": st.column_config.TextColumn(width="large")},
        )
        st.markdown("**内部五折 · 20 张留出图**")
        st.dataframe(
            [row(r) for r in get_group("B12") + get_group("B13")], hide_index=True, width="stretch"
        )
        st.markdown("**全量训练 · B14**")
        st.caption(get_group("B14")[0]["conclusion"])
        st.dataframe(
            [
                {
                    "版本": r["id"],
                    "方式": r["kind"],
                    "已保存掩码": r["predictions"],
                    "独立测试成绩": "无金标",
                }
                for r in get_group("B14")
            ],
            hide_index=True,
        )
        return
    key = "0.35"
    if view == "随机种子":
        tag = st.selectbox(
            "选择实验", ["B10", "B11", "B12 · B2", "B12 · B11", "B14"] + [f"B{i}" for i in range(10)]
        )
        group = [
            r
            for r in get_group(tag.split(" ")[0])
            if isinstance(r["seed"], str)
            and (" · " not in tag or r["id"].split("-")[1] == tag.split(" · ")[1])
        ]
        selections = [(r, key) for r in group]
        if tag == "B14":
            st.caption("仅比较训练末轮 BCE。此处没有独立测试得分。")
            st.dataframe(
                [
                    {"版本": r["id"], "种子": r["seed"], "训练 BCE": fmt(r["train_bce"][r["seed"]])}
                    for r in group
                ],
                hide_index=True,
            )
        else:
            dice = [metrics_at(r)["dice"] for r in group]
            st.caption(
                f"固定划分和配置，三个种子 Dice 最大值与最小值之差为 {max(dice)-min(dice):.5f}。"
            )
    elif view == "阈值变化":
        options = [u for u, r in catalog.items() if len(r["scores"]) > 1]
        uid = st.selectbox("固定模型与种子", options, index=options.index("B10-42"), key="curve_model")
        r = catalog[uid]
        import pandas as pd

        data = pd.DataFrame(
            [
                {
                    "阈值": float(t),
                    **{METRICS[m]: s[m] for m in ("dice", "iou", "precision", "sensitivity")},
                }
                for t, s in r["scores"].items()
            ]
        )
        st.line_chart(data, x="阈值", height=285)
        st.caption("仅查阅保存的逐图均值。阈值变化影响预测掩码，模型权重始终相同。")
        left, right = st.columns(2)
        keys = list(r["scores"])
        a = left.selectbox("记录 A", keys, index=keys.index("0.35"), key="curve_a")
        b = right.selectbox("记录 B", keys, index=keys.index("0.40"), key="curve_b")
        selections = [(r, a), (r, b)]
    elif view == "单模型与集成":
        st.caption(
            "B13 使用 B12 的同折权重。单模型得分均值先评分再平均，集成先平均浮点概率、再二值化评分。"
        )
        selections = [
            (catalog[uid], key)
            for uid in ("B12-B11-42", "B12-B11-123", "B12-B11-2026", "B13-single", "B13-ensemble")
        ]
        st.info(catalog["B13-ensemble"]["conclusion"])
    else:
        left, right = st.columns(2)
        ids = list(catalog)
        a = left.selectbox("版本 A", ids, index=ids.index("B10-42"))
        b = right.selectbox("版本 B", ids, index=ids.index("B11-42"))
        selections = [(catalog[a], key), (catalog[b], key)]
    if len(selections) != 2:
        if not (view == "随机种子" and tag == "B14"):
            st.dataframe([row(r, t) for r, t in selections], hide_index=True, width="stretch")
    else:
        left_row, right_row = [row(r, t) for r, t in selections]
        st.dataframe(
            [{"对比项": k, "记录 A": v, "记录 B": right_row[k]} for k, v in left_row.items()],
            hide_index=True,
            width="stretch",
            height="content",
        )
        st.info(diagnosis(*selections))
        for col, (r, t) in zip(st.columns(2), selections):
            with col:
                st.markdown(f"**{r['id']} · {t}**")
                render_picture(r, t)
    st.button(
        "让助手总结这组记录",
        key="compare_stored",
        type="primary",
        on_click=open_comparison,
        args=([(r["id"], t) for r, t in selections],),
    )
    with st.container(horizontal=True):
        for i, (r, t) in enumerate(selections):
            st.button(
                f"详情 · {r['id']} · {t}", key=f"record_{i}", on_click=goto_version, args=(r["id"], t)
            )


def goto_version(uid, key):
    select_version(uid)
    st.session_state["version_key_" + uid] = key
