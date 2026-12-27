"""Experiment-first learning flow built on the B18 catalog."""

from html import escape
import streamlit as st
from course import (
    LESSONS,
    STEPS,
    GUIDE,
    display,
    parameters,
    interpret,
    findings,
    log_text,
    differences,
    delta_text,
    COUNTS,
)
from version_library import versions, metrics_at, scope_name, row, get_group, mean_scores, fmt
from image_evidence import case, image_summary, REGIONS, LAYERS, LEGEND, HINT
from ui_agent import ask_panel, answer_block
from lesson_agent import comparison_lines, reason_topics, HYP, notes, TAG_TOPIC
from learning_report import make_report


def select_version(uid, key="0.35"):
    st.session_state.lesson_target = (uid, key)
    st.session_state.workspace = "实验学习"


def open_compare(pairs):
    st.session_state.compare_target = list(pairs)
    st.session_state.workspace = "实验对比"


def heading(i, title):
    st.html(f'<h3 class="chapter"><span>{i:02d}</span>{escape(title)}</h3>')


def remember(pairs):
    history = st.session_state.setdefault("reading_log", [])
    if not history or history[0] != pairs:
        history.insert(0, list(pairs))
        del history[30:]


def describe(uid):
    r = versions()[uid]
    return (
        f"{uid}　{LESSONS[r['experiment']][0]} · {r['kind']}"
        if r["experiment"] in ("B12", "B13", "B14")
        else f"{uid}　{LESSONS[r['experiment']][0]}"
    )


def fields(d):
    rows = "".join(f"<div><dt>{escape(k)}</dt><dd>{escape(str(v))}</dd></div>" for k, v in d.items())
    st.html('<dl class="version-fields">' + rows + "</dl>")


def picture_grid(pics, key):
    if not pics:
        return
    with st.container(key=key):
        cols = st.columns(len(pics), gap="small")
        for col, (name, blob) in zip(cols, pics):
            if blob:
                col.image(blob, caption=name, width="stretch")
            else:
                col.caption(name + " · 未记录")


def get_area(prefix="single"):
    return st.selectbox(
        "同步放大区域", REGIONS, key=prefix + "_area", help="按三行三列定位。局部测量不改变原始评分。"
    )


def picture_set(uid, t, region, layer, idx=0):
    item = case(uid, t, region)
    pics = item["pictures"]
    key = "archivegrid" + str(idx)
    if uid == "B13-single":
        picture_grid([(n, pics.get(n)) for n in ["原图", "人工金标"]], key)
        picture_grid(
            [
                ("种子 " + seed, case("B12-B11-" + seed, t, region)["pictures"].get(layer))
                for seed in versions()[uid]["seed"]
            ],
            key + "members",
        )
    elif versions()[uid]["split"] == "unlabelled":
        picture_grid([(n, pics.get(n)) for n in ["原图", "预测"]], key)
    elif pics:
        names = ["原图", "预测", "人工金标"] + ([layer] if layer != "预测" else [])
        picture_grid([(n, pics.get(n)) for n in names], key)
    st.caption(item["status"])
    if item["stats"]:
        st.markdown(image_summary(item["stats"]))
    return item


def pictures(pairs, prefix):
    same = len({versions()[uid]["example"] for uid, t in pairs}) == 1
    if not same:
        st.warning("代表图来自不同样本，仅分别展示全图。不能把它们当作同一区域的前后变化。")
    labelled = any(versions()[uid]["split"] != "unlabelled" for uid, t in pairs)
    if same and labelled:
        left, right = st.columns([1, 2.6])
        with left:
            region = get_area(prefix)
        with right:
            layer = st.segmented_control(
                "对照图层", LAYERS, default="叠加", required=True, key=prefix + "_layer"
            )
    else:
        region = get_area(prefix) if same else REGIONS[0]
        layer = "叠加"
    if labelled:
        st.caption(LEGEND[layer])
    if len(pairs) > 1 and same:
        compare_layer = layer if labelled else "预测"
        valid = [
            (u + " · " + t, case(u, t, region)["pictures"].get(compare_layer))
            for u, t in pairs
            if u != "B13-single"
        ]
        if len(valid) >= 2:
            st.caption("同一区域横向比较 · " + compare_layer)
            picture_grid(valid, "archivegridcross")
    for i, (uid, t) in enumerate(pairs):
        r = versions()[uid]
        st.markdown(f"**{uid}　·　{r['example']}　·　阈值 {t}**")
        picture_set(uid, t, region, layer, i)
    if labelled:
        with st.expander("细粗划分、弱对比和断裂怎么看"):
            st.write(HINT)
            st.write(
                "在金标中心线上用八邻域统计覆盖片段，减掉至少命中一次的原始连通分支数。整支漏检时片段数也可能减少。该量不直接衡量血管边缘是否平滑。"
            )
    return region


def metric_grid(r, t):
    s = metrics_at(r, t)
    if not s:
        st.warning("无人工血管金标。以下指标均未记录，训练损失无法代替独立测试成绩。")
    tiles = []
    for k, (title, meaning, formula) in GUIDE.items():
        value = s.get(k)
        tiles.append(
            f"<article><b>{title}</b><strong>{display(k,value)}</strong><p>{meaning}</p><small>{interpret(k,value)}</small></article>"
        )
    st.html('<section class="reading-metrics">' + "".join(tiles[:8]) + "</section>")
    with st.expander("补充指标与计算方法"):
        st.html('<section class="reading-metrics">' + "".join(tiles[8:]) + "</section>")
        st.caption("TP 是正确血管，TN 是正确背景，FP 是误检，FN 是漏检。先对每张图评分，再求均值。")
        fields({v[0]: v[2] for v in GUIDE.values()})
    if r.get("folds"):
        with st.expander("各折指标"):
            st.dataframe(
                [
                    {"折号": n, **{GUIDE[m][0]: display(m, v) for m, v in vals.items()}}
                    for n, vals in r["folds"].items()
                ],
                hide_index=True,
                width="stretch",
            )


def threshold_chart(r):
    if len(r["scores"]) < 2:
        return
    with st.expander("查看同一模型的历史阈值曲线"):
        import pandas as pd

        st.line_chart(
            pd.DataFrame(
                [
                    {
                        "阈值": float(k),
                        **{
                            name: s[m]
                            for m, name in (
                                ("dice", "Dice"),
                                ("iou", "IoU"),
                                ("precision", "精确率"),
                                ("sensitivity", "灵敏度"),
                            )
                        },
                    }
                    for k, s in r["scores"].items()
                ]
            ),
            x="阈值",
            height=245,
        )
        st.caption("历史曲线只供观察，固定的公平比较阈值为 0.35。AP 按概率排序，不随单一阈值改变。")


def export(pairs, region, answer):
    with st.expander("导出实验学习报告"):
        st.caption(
            "HTML 可在浏览器离线打开和打印。默认只导出参数、证据和解释，勾选后会包含本机样本图，请遵守数据集使用条款。"
        )
        include = st.checkbox("嵌入当前区域的代表图", key="embed_examples")
        st.download_button(
            "下载 HTML 报告",
            make_report(pairs, region, answer, include),
            file_name="retina_" + "_".join(u + "_" + t for u, t in pairs) + ".html",
            mime="text/html",
            on_click="ignore",
            key="download_lesson",
        )


def default_pair(uid, t):
    r = versions()[uid]
    if uid == "B13-ensemble":
        return ("B13-single", t)
    if uid == "B13-single":
        return ("B13-ensemble", t)
    if r["experiment"] == "B14":
        return ("B14-123" if uid == "B14-ensemble" else "B14-ensemble", t)
    if r["experiment"] == "B12":
        return (uid.replace("-B2-", "-B11-") if "-B2-" in uid else uid.replace("-B11-", "-B2-"), t)
    return (uid, "0.40" if t == "0.35" else "0.35")


def version_page():
    state = st.session_state
    catalog = versions()
    current = state.pop("lesson_target", None)
    if current:
        state.catalog_id = current[0]
        state["version_key_" + current[0]] = current[1]
    state.setdefault("catalog_id", state.get("active_lesson", ("B10-42", "0.35"))[0])
    with st.container(key="singlepicker"):
        left, right = st.columns([2.4, 1])
    uid = left.selectbox("实验版本", list(catalog), format_func=describe, key="catalog_id")
    r = catalog[uid]
    keys = list(r["scores"])
    state.setdefault(
        "version_key_" + uid,
        state.active_lesson[1] if state.get("active_lesson", (None,))[0] == uid else "0.35",
    )
    t = right.selectbox("查阅阈值", keys, key="version_key_" + uid, disabled=len(keys) == 1)
    state.active_lesson = (uid, t)
    pairs = [(uid, t)]
    remember(pairs)
    title, goal, tip = LESSONS[r["experiment"]]
    st.html(
        f'<section class="brief"><div>{escape(scope_name(r))}　/　{r["n_images"]} 张图　/　{escape(uid)}</div><h2>{escape(title)}</h2><p>{escape(goal)}</p></section>'
    )
    heading(1, "实验设置")
    p = parameters(r, t)
    visible = ("网络", "训练种子", "输入尺寸", "训练轮数", "损失函数", "增强")
    with st.container(key="paramsgroup"):
        fields({k: p[k] for k in visible})
    st.caption(r["dataset"] + "　·　" + p["推理方式"])
    with st.expander("完整参数、训练日志与记录来源"):
        fields({k: v for k, v in p.items() if k not in visible})
        st.caption("实验时间取自本次运行目录的时间戳。未记录的字段不作推断。")
        st.write(log_text(r))
        if r["log"]:
            st.dataframe(r["log"], hide_index=True, width="stretch")
        st.text("\n".join(r["sources"]))
        st.dataframe(r["weights"], hide_index=True, width="stretch")
    heading(2, "对照代表图")
    st.caption("学习提示　" + tip)
    region = pictures(pairs, "single")
    heading(3, "读懂评价指标")
    st.caption(
        f"{scope_name(r)} · {r['n_images']} 张图 · 阈值 {t}。以下是该记录的总体结果，与上方单图局部测量分开。"
    )
    metric_grid(r, t)
    threshold_chart(r)
    heading(4, "本次实验说明")
    st.markdown("**验证目标**　" + goal)
    st.markdown("**当前观察**　" + findings(r, t))
    st.markdown("**原实验整体结论 · 0.35**　" + r["conclusion"])
    st.markdown("**继续观察**　" + tip)
    heading(5, "助手解释与提问")
    st.caption("以下说明由本机归档生成，提问后才会请求所选模型。")
    st.markdown(
        "**实验事实**　"
        + (
            "当前记录只有无标注推理结果。"
            if not metrics_at(r, t)
            else "以本页总体指标和已存代表图为依据，单图表现不代表整组成绩。"
        )
    )
    st.markdown("**可能原因**　" + HYP[TAG_TOPIC.get(r["experiment"], "metrics")])
    st.markdown(
        "**仍需验证**　"
        + (
            "没有金标，无法根据预测覆盖范围判断分割质量。"
            if not metrics_at(r, t)
            else "单个样本和一次训练无法确定偏差原因。请结合多种子或同折对照。"
        )
    )
    answer = ask_panel(pairs, region)
    heading(6, "学习相关概念")
    for k in dict.fromkeys([TAG_TOPIC.get(r["experiment"], "metrics"), "threshold", "thin"]):
        d = notes()[k]
        with st.expander(d["title"]):
            st.write(d["text"])
    export(pairs, region, answer)
    with st.container(horizontal=True):
        st.button(
            "选择其他版本做对比",
            on_click=open_compare,
            args=([pairs[0], default_pair(uid, t)],),
            key="start_compare",
            type="primary",
        )
        st.button("打开学习路径", on_click=nav, args=("学习路径",))


def nav(page):
    st.session_state.workspace = page


def choose_pairs():
    state = st.session_state
    active = state.get("active_lesson", ("B10-42", "0.35"))
    initial = state.pop("compare_target", None)
    saved = initial or state.get("chosen_pairs") or [active, default_pair(*active)]
    if initial:
        state.compare_count = len(initial)
    state.setdefault("compare_count", len(saved))
    count = st.selectbox(
        "对比数量", [2, 3, 4], format_func=lambda n: f"{n} 条记录", key="compare_count"
    )
    pairs = []
    for i in range(count):
        letter = "ABCD"[i]
        u, k = (
            saved[i]
            if i < len(saved)
            else [("B10-42", "0.35"), ("B10-123", "0.35"), ("B10-2026", "0.35"), ("B0-42", "0.35")][i]
        )
        with st.container(key="pairrow" + letter):
            left, right = st.columns([2.4, 1])
            if initial:
                state["compare_" + letter] = u
            state.setdefault("compare_" + letter, u)
            uid = left.selectbox(
                "版本 " + letter, list(versions()), format_func=describe, key="compare_" + letter
            )
            key = "threshold_" + letter + uid
            if initial:
                state[key] = k
            state.setdefault(key, k if uid == u else "0.35")
            scores = list(versions()[uid]["scores"])
            t = right.selectbox("阈值 " + letter, scores, disabled=len(scores) == 1, key=key)
            pairs.append((uid, t))
    if len(set(pairs)) != len(pairs):
        st.info("有重复的版本与阈值，请另选一条记录。")
        return []
    state.chosen_pairs = pairs
    return pairs


def compare_table(pairs):
    configs = [parameters(versions()[u], t) for u, t in pairs]
    labels = list("ABCD"[: len(pairs)])
    keys = dict.fromkeys(k for cfg in configs for k in cfg)
    changed = []
    same = []
    for k in keys:
        vals = [p.get(k, "未记录") for p in configs]
        (same if len(set(vals)) == 1 else changed).append({"参数": k, **dict(zip(labels, vals))})
    st.caption("　／　".join(f"{l}  {u} · {t}" for l, (u, t) in zip(labels, pairs)))
    if changed:
        st.dataframe(changed, hide_index=True, height="content", width="stretch")
    else:
        st.caption("已记录的参数相同。")
    if same:
        with st.expander("查看相同设置和共同缺失项"):
            st.dataframe(same, hide_index=True, height="content", width="stretch")
    heading(2, "指标与变化量")
    values = [metrics_at(versions()[u], t) for u, t in pairs]
    deltas = [differences(pairs[0], b)[1] for b in pairs[1:]]
    if not all(deltas):
        st.warning("跨评价范围或缺少金标的版本仅并列呈现，差值记为不可比。")
    st.caption("括号内为相对 A 的变化。召回和精确率按百分点计算，误检及漏检按每图平均像素数计算。")
    data = []
    for k, (label, _, _) in GUIDE.items():
        line = {"指标": label, "A": display(k, values[0].get(k))}
        for l, v, d in zip(labels[1:], values[1:], deltas):
            line[l] = (
                display(k, v.get(k))
                + "（"
                + (delta_text(k, d[k]) if k in d else "不可比" if not d else "缺数据")
                + "）"
            )
        data.append(line)
    st.dataframe(data, hide_index=True, height="content", width="stretch")
    if all(deltas):
        import pandas as pd

        rows = [
            {"指标": GUIDE[k][0], **{label: v[k] for label, v in zip(labels, values)}}
            for k in list(GUIDE)[:6]
            if all(k in v for v in values)
        ]
        if rows:
            st.bar_chart(pd.DataFrame(rows), x="指标", stack=False, height=260)
    if len(set(uid for uid, t in pairs)) == 1:
        threshold_chart(versions()[pairs[0][0]])


def experiments_page():
    st.subheader("实验对比")
    st.caption("从学过的单个实验出发。建议先固定种子和阈值，每次只换一项条件。")
    with st.expander("常用对照与实验总览"):
        with st.container(horizontal=True):
            for name, items in [
                ("同模型不同阈值", [("B10-42", "0.35"), ("B10-42", "0.40")]),
                ("不同种子", [("B10-" + s, "0.35") for s in ("42", "123", "2026")]),
                ("单模型与集成", [(x, "0.35") for x in ("B13-single", "B13-ensemble", "B12-B11-123")]),
            ]:
                st.button(name, on_click=open_compare, args=(items,))
        overview()
    heading(1, "选择记录与核对参数")
    pairs = choose_pairs()
    if not pairs:
        return
    remember(pairs)
    compare_table(pairs)
    heading(3, "图像对照")
    region = pictures(pairs, "comparison")
    heading(4, "差异从哪里来")
    st.markdown("**实验事实**")
    for line in comparison_lines(pairs, region):
        st.write(line)
    st.markdown("**可能原因**")
    for k in reason_topics(pairs):
        st.write(HYP[k])
    if not reason_topics(pairs):
        st.write("未找到可以单独解释差异的已记录变量。")
    st.markdown(
        "**仍需验证**　观察差异不等于已证明原因。多项参数同时变化时，应进一步做同种子、同划分的单变量对照。"
    )
    answer = ask_panel(pairs, region)
    export(pairs, region, answer)
    with st.container(horizontal=True):
        for i, (uid, t) in enumerate(pairs):
            st.button(
                f"单独学习 {'ABCD'[i]} · {uid}",
                key="learn_" + str(i),
                on_click=select_version,
                args=(uid, t),
            )


def path_page():
    st.subheader("学习路径")
    st.caption("按顺序练习，或选一项进入对应实验。勾选的进度只在本次会话保留。")
    done = st.session_state.setdefault("finished", set())
    st.progress(len(done) / len(STEPS), text=f"完成 {len(done)} / {len(STEPS)}")
    for i, (title, task, uid, t) in enumerate(STEPS, 1):
        with st.container(border=True):
            st.markdown(f"**{i:02d}　{title}**")
            st.write(task)
            with st.container(horizontal=True, vertical_alignment="center"):
                if i == 8:
                    st.button(
                        "比较两个方案",
                        key="path_8",
                        on_click=open_compare,
                        args=([(uid, t), ("B12-B2-42", t)],),
                    )
                else:
                    st.button(
                        f"进入 {uid} · {t}",
                        key="path_" + str(i),
                        on_click=select_version,
                        args=(uid, t),
                    )
                if st.checkbox("已理解", key=f"done_{i}", value=i in done) != (i in done):
                    done.symmetric_difference_update({i})
                    st.rerun()
    st.subheader("概念与资料索引")
    for d in notes().values():
        with st.expander(d["title"]):
            st.write(d["text"])
            if d["source"].startswith("https"):
                st.link_button("查看论文原文", d["source"])
            else:
                st.caption(d["source"])


def history_page():
    st.subheader("学习历史")
    st.caption("仅保留本次会话最近 30 次查阅和 25 次问答，刷新网页会清空。")
    views = st.session_state.get("reading_log", [])
    if not views:
        st.caption("暂无查阅记录。")
    for i, pairs in enumerate(views):
        title = "　/　".join(u + " · " + t for u, t in pairs)
        if len(pairs) == 1:
            st.button(title, key=f"restore{i}", on_click=select_version, args=pairs[0])
        else:
            st.button(title, key=f"restore{i}", on_click=open_compare, args=(pairs,))
    st.subheader("历史问答")
    for x in st.session_state.get("study_history", []):
        with st.expander(x["backend"] + " · " + x["question"][:55]):
            st.text(x["question"])
            st.caption("、".join(f"{u} · {t}" for u, t in x["pid"][0]) + " · " + x["pid"][1])
            answer_block(x["answer"])


def overview():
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
