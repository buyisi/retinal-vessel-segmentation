"""Local retinal-vessel segmentation and Agent UI (Streamlit)."""

from html import escape
from hashlib import sha256
import json
from io import BytesIO
from pathlib import Path
from uuid import uuid4
from model_modes import MODES, FIXED, available, predict, compare_modes
from version_library import versions, fmt
from study_pages import version_page, experiments_page, select_version, path_page, history_page

import streamlit as st
from PIL import Image, ImageChops, ImageStat, UnidentifiedImageError

from comparison import compare_prediction_to_manual

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
DRIVE_IMAGE_DIRS = (
    PROJECT_ROOT / "data" / "DRIVE" / "test" / "images",
    PROJECT_ROOT / "data" / "DRIVE" / "training" / "images",
)


def inspect_image(image, original_mode):
    """Run basic input checks; these checks do not identify retinal anatomy."""
    width, height = image.size
    warnings = []
    blockers = []

    if width < 64 or height < 64:
        blockers.append("图像任一边小于 64 像素，信息量太少，暂不建议分割。")
    elif width < 512 or height < 512:
        warnings.append("图像至少一边小于 512 像素，模型会放大到模型输入尺寸，细小血管可能丢失。")

    aspect_ratio = width / height
    if aspect_ratio < 0.80 or aspect_ratio > 1.25:
        warnings.append(
            "宽高比例明显偏离 DRIVE 近方形图像，当前模型会缩放到模型输入尺寸，可能产生拉伸。"
        )

    if original_mode in {"1", "L", "I", "F"}:
        warnings.append("原图是灰度图，模型训练输入是 RGB 彩色眼底图，程序会转成 RGB 后再处理。")
    else:
        red, green, blue = image.split()
        same_channels = (
            ImageChops.difference(red, green).getbbox() is None
            and ImageChops.difference(green, blue).getbbox() is None
        )
        if same_channels:
            warnings.append("三个颜色通道几乎相同，图像看起来接近灰度，与训练用彩色图有差异。")

    channel_std = ImageStat.Stat(image).stddev
    if max(channel_std) < 2.5:
        blockers.append("图像几乎没有明暗变化，可能是空白图或全黑图，暂不建议分割。")

    if blockers:
        status = "基础检查不通过"
    elif warnings:
        status = "可以尝试，但有风险"
    else:
        status = "基础输入条件通过"

    return {
        "status": status,
        "warnings": warnings,
        "blockers": blockers,
        "width": width,
        "height": height,
        "aspect_ratio": aspect_ratio,
        "original_mode": original_mode,
    }


def find_exact_drive_image(upload_bytes):
    """Return a local DRIVE file only when its bytes exactly match the upload."""
    upload_hash = sha256(upload_bytes).digest()
    for directory in DRIVE_IMAGE_DIRS:
        if not directory.is_dir():
            continue
        for candidate in directory.iterdir():
            if candidate.is_file() and candidate.suffix.lower() in {".tif", ".tiff"}:
                try:
                    if sha256(candidate.read_bytes()).digest() == upload_hash:
                        return candidate
                except OSError:
                    continue
    return None


def persist_comparison_result(comparison, segmentation_result, label_name):
    """Save the latest masks, error overlay, and a small metrics report locally."""
    comparison_dir = Path(segmentation_result["prediction_path"]).parent / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    overlay_path = comparison_dir / "ui_latest_error_overlay.png"
    prediction_mask_path = comparison_dir / "ui_latest_prediction_binary.png"
    manual_mask_path = comparison_dir / "ui_latest_manual_binary.png"
    report_path = comparison_dir / "ui_latest_comparison.json"

    overlay_path.write_bytes(comparison["error_overlay_png"])
    prediction_mask_path.write_bytes(comparison["prediction_mask_png"])
    manual_mask_path.write_bytes(comparison["manual_mask_png"])

    report = {key: value for key, value in comparison.items() if not key.endswith("_png")}
    report.update(
        {
            "input_filename": segmentation_result["input_filename"],
            "manual_label_filename": label_name,
            "threshold_used": segmentation_result["threshold_used"],
            "prediction_file": Path(segmentation_result["prediction_path"]).name,
            "error_overlay_file": overlay_path.name,
            "prediction_mask_file": prediction_mask_path.name,
            "manual_mask_file": manual_mask_path.name,
        }
    )
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "error_overlay_path": str(overlay_path),
        "prediction_mask_path": str(prediction_mask_path),
        "manual_mask_path": str(manual_mask_path),
        "report_path": str(report_path),
    }


st.set_page_config(
    page_title="眼底血管分割实验学习助手",
    page_icon="🩺",
    layout="wide",
)


state = st.session_state
VERSIONS, EXPERIMENTS, PATH, ANALYSIS, LOG = "实验学习", "实验对比", "学习路径", "图像分割", "历史记录"
PAGES = (VERSIONS, EXPERIMENTS, PATH, ANALYSIS, LOG)
STEPS = ("上传原图", "固定推理", "查看结果", "对比验证")
state.setdefault("stage", 0)
state.setdefault("mode", next((uid for uid in FIXED if available(uid)), FIXED[0]))
state.setdefault("runs", [])
session_dir = OUTPUT_DIR / "ui" / state.setdefault("session_id", uuid4().hex)


def go_chat():
    state.workspace = VERSIONS


def start_prediction():
    if image_error or image is None:
        st.error("无法读取图片，请检查原图格式。")
    elif image_check["blockers"]:
        for notice in image_check["blockers"]:
            st.error(notice)
    elif not weights_ready:
        st.warning("本机缺少该版本权重，请使用已部署的固定模型。")
    else:
        try:
            with st.spinner(f"正在使用 {mode} 提取血管…"):
                remember(
                    predict(
                        image_bytes,
                        find_exact_drive_image(image_bytes),
                        mode,
                        session_dir / uuid4().hex / mode,
                    )
                )
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            st.error(f"推理未完成。{exc}")
        else:
            st.rerun()
    st.button("重新选图", on_click=change_picture)


def clear_scores():
    for key in ("manual_comparison_result", "manual_comparison_error", "mode_results"):
        state.pop(key, None)


def clear_prediction():
    clear_scores()
    state.pop("segment_result", None)
    state.pop("segment_error", None)


def open_stage(step, view="金标对比"):
    if state.workspace != ANALYSIS:
        state.workspace = ANALYSIS
    state.stage = step
    if step == 3:
        state.last_check = view
        state.check_view = view


def change_picture():
    clear_prediction()
    for key in ("photo", "label", "active_segment", "file_problem"):
        state.pop(key, None)
    state.stage = 0
    if state.workspace != ANALYSIS:
        state.workspace = ANALYSIS


def choose_picture(file):
    change_picture()
    state.mode = state.published_model
    state.photo = file
    state.stage = 1


def choose_label(file=None):
    clear_scores()
    state.label = file


def remember(run):
    clear_scores()
    state.active_segment = (upload_hash, mode, threshold)
    state.segment_result = dict(
        **run,
        upload_hash=upload_hash,
        input_bytes=image_bytes,
        input_filename=uploaded_file.name,
        threshold_used=threshold,
    )
    state.stage = 2
    state.runs.insert(
        0,
        dict(
            file=uploaded_file.name,
            mode=mode,
            threshold=threshold,
            percent=run["predicted_vessel_pixel_percent"],
            elapsed=run["elapsed_seconds"],
            device=run["device"],
            mask=run["prediction_path"],
            probability=run["probability_path"],
        ),
    )
    del state.runs[20:]


def stats(items):
    cells = "".join(
        f"<div><small>{escape(label)}</small><strong>{escape(str(number))}</strong></div>"
        for label, number in items
    )
    st.html(f'<section class="figure-stats">{cells}</section>')


def local_file(path):
    copy = BytesIO(path.read_bytes())
    copy.name = path.name
    return copy


def load_sample(path):
    try:
        choose_picture(local_file(path))
    except OSError:
        state.file_problem = "本机示例已移动，请上传图片。"


def take_upload(key, callback):
    if state.get(key) is not None:
        callback(state[key])


def matching_gold():
    if not image_bytes:
        return None
    path = find_exact_drive_image(image_bytes)
    if not path or not path.stem.endswith("_training"):
        return None
    label = path.parent.parent / "1st_manual" / (path.stem.split("_")[0] + "_manual1.gif")
    return label if label.is_file() else None


def show_steps():
    nodes = []
    for i, name in enumerate(STEPS):
        cls = "current" if i == state.stage else ("past" if i < state.stage else "")
        n = "✓" if i < state.stage else i + 1
        nodes.append(f'<div class="node {cls}"><b>{n}</b>{name}</div>')
    st.html('<div class="flow">' + "<i></i>".join(nodes) + "</div>")


def select_image():
    deployed = [uid for uid in FIXED if available(uid)]
    if not deployed:
        st.warning("当前未部署推理权重。模型版本和实验记录仍可查阅。")
        return
    selected = st.selectbox(
        "已发布的固定模型",
        deployed,
        index=deployed.index(mode) if mode in deployed else 0,
        format_func=lambda uid: f"{uid} · {versions()[uid]['kind']} · {versions()[uid]['config']['size']} × {versions()[uid]['config']['size']}",
        key="published_model",
    )
    st.caption(
        f"固定阈值 {versions()[selected]['threshold']:.2f} · 选图后自动在本机推理。此处仅可选用已发布版本。"
    )
    sample = DRIVE_IMAGE_DIRS[1] / "21_training.tif"
    left, right = st.columns([1.22, 1]) if sample.is_file() else (st.container(), None)
    with left, st.container(key="filebox"):
        st.subheader("选择一张眼底照片")
        st.caption("上传彩色原图，人工血管标注可以在分割后添加。")
        st.file_uploader(
            "上传眼底照片",
            type=["tif", "tiff", "png", "jpg", "jpeg"],
            key="image_upload",
            label_visibility="collapsed",
            on_change=take_upload,
            args=("image_upload", choose_picture),
        )
        st.caption("支持 TIFF、PNG、JPG · 最多 1600 万像素 · 在本机处理，无需 API 密钥")
        if state.get("file_problem"):
            st.warning(state.file_problem)
    if right is not None:
        with right, st.container(key="example"):
            st.subheader("试用本机示例")
            try:
                with Image.open(sample) as source:
                    preview = source.convert("RGB")
                with st.container(
                    horizontal=True, wrap=False, vertical_alignment="center", gap="medium"
                ):
                    st.image(preview, width=88)
                    with st.container():
                        st.markdown("**DRIVE · 21 号眼底图**")
                        st.caption(
                            "训练样本，可体验人工标注对比。"
                            if (sample.parent.parent / "1st_manual/21_manual1.gif").is_file()
                            else "训练样本，仅用于演示。"
                        )
                st.button(
                    "使用这张示例",
                    icon=":material/arrow_forward:",
                    icon_position="right",
                    key="use_sample",
                    on_click=load_sample,
                    args=(sample,),
                    width="stretch",
                )
            except (OSError, ValueError):
                st.caption("示例暂不可用，请上传自己的图片。")
    st.button(
        "进入实验学习与问答",
        type="tertiary",
        on_click=go_chat,
        icon=":material/menu_book:",
        key="read_notes",
    )


def download_image(title, data, suffix):
    st.download_button(
        title,
        data,
        file_name=f"{Path(uploaded_file.name).stem}_{mode}_{suffix}.png",
        mime="image/png",
        on_click="ignore",
        icon=":material/download:",
    )


def modes_page():
    st.subheader("同图比较 · 三个已发布版本")
    st.caption(
        f"共用阈值 {threshold:.2f} · 原始模式为 V1.0 · 快速使用 B14 种子 123 · 集成使用三个种子的平均概率"
    )
    st.caption("B14 已用 DRIVE 21–40 号图训练，这些图只适合演示。")
    if manual_label_file:
        st.caption(f"使用当前金标 {manual_label_file.name}。可到「金标对比」更换或移除。")
    else:
        st.caption("当前只比较预测和速度。若要计算 Dice，请先在「金标对比」添加标注。")
    ready = (
        can_segment
        and all(available(uid) for uid in MODES)
        and not manual_label_error
        and (not manual_label_bytes or manual_label_size == image.size)
    )
    if not all(available(uid) for uid in MODES):
        st.warning("对比需要原始权重和完整 B14 权重。")
    elif not image:
        st.info("请先上传眼底图。")
    elif not ready:
        st.warning("请检查图片和金标格式、尺寸。")
    if st.button("运行三模式对比", disabled=not ready, type="primary"):
        st.session_state.pop("mode_results", None)
        try:
            with st.spinner("正在本机运行并计时…"):
                st.session_state["mode_results"] = compare_modes(
                    image_bytes,
                    manual_label_bytes,
                    find_exact_drive_image(image_bytes),
                    session_dir / "compare",
                )
        except Exception as exc:
            st.error(f"对比失败，请检查权重和标注。{exc}")
    if "mode_results" in st.session_state:
        rows, pictures = st.session_state["mode_results"]
        with st.container(key="modesgrid"):
            cols = st.columns(4)
        cols[0].image(image, caption="原图", width="stretch")
        for col, title, pic in zip(cols[1:], MODES, pictures):
            col.image(pic, caption=title, width="stretch")
        if manual_label_bytes:
            st.caption(
                "绿为重合，红为误检，蓝为漏检。金标骨架距背景 ≤2 像素归为细中心线，其余归为粗中心线。"
            )
        else:
            st.info("白色表示预测血管。没有金标时只能比较输出和速度，不能判断准确率。")
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption(
            "耗时为预热后 5 次前向推理中位数，不含读图与加载。上传图与本地 DRIVE 完全匹配时使用视野掩膜。"
        )
        st.caption("此处是当前图像的推理结果。学习助手仅解释归档实验。")


def result_page():
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.subheader("分割结果")
        st.button("查看版本档案", key="view_model", on_click=select_version, args=(mode,))
    mask = Path(result["prediction_path"])
    prob = Path(result["probability_path"])
    if not mask.is_file() or not prob.is_file():
        st.error("结果文件已移动，请重新选图。")
        st.button("重新选图", on_click=change_picture)
        return
    st.caption(
        f"{uploaded_file.name} · {mode} · 阈值 {threshold:.2f} · "
        f"{result['device'].upper()} · 推理 {result['elapsed_seconds']*1000:.1f} ms"
    )
    for message in image_check["warnings"]:
        st.warning(message)
    matched = find_exact_drive_image(image_bytes)
    if matched and matched.stem.endswith("_training"):
        if mode.startswith("B14") or (mode.startswith("B10") and int(matched.stem[:2]) <= 30):
            st.info("这张图参与过该模型的训练。对比只用于学习，不代表独立测试表现。")
        else:
            st.caption("这张图属于 DRIVE 训练集，单图表现不代表独立测试成绩。")
    figure, controls = st.columns([1.16, 1])
    with figure, st.container(key="report"):
        with Image.open(mask) as opened:
            prediction = opened.convert("L")
        with Image.open(prob) as opened:
            probability = opened.convert("L")
        selection = st.segmented_control(
            "查看图层",
            ["原图与预测", "血管叠加", "二值掩膜", "概率图", "原图"],
            required=True,
            default="原图与预测",
            key="view_layer",
            label_visibility="collapsed",
        )
        red = Image.composite(Image.new("RGB", image.size, (255, 0, 50)), image, prediction)
        overlay = Image.blend(image, red, 0.62)
        options = {
            "血管叠加": (overlay, "红色标出预测血管"),
            "二值掩膜": (prediction, "白色表示预测血管"),
            "概率图": (probability, "越亮，预测为血管的概率越高"),
            "原图": (image, "未叠加预测结果"),
        }
        if selection == "原图与预测":
            for col, picture, title in zip(st.columns(2), [image, prediction], ["原图", "预测掩码"]):
                col.image(picture, caption=title, width="stretch")
        else:
            pic, hint = options[selection]
            with st.container(horizontal=True, horizontal_alignment="center"):
                st.image(pic, width=390, caption=hint)
    with controls, st.container(key="nextsteps"):
        st.subheader("接下来做什么")
        st.markdown(
            f"预测血管占比 **{result['predicted_vessel_pixel_percent']:.2f}%**"
            + ("（视野内）" if result["fov_mask_applied"] else "（全图）")
        )
        st.caption("占比表示模型画了多少血管。有人工标注时，可以计算 Dice 判断重合程度。")
        st.button(
            "对比人工金标",
            type="primary",
            key="to_gold",
            on_click=open_stage,
            args=(3,),
            width="stretch",
        )
        st.button(
            "比较三种模式", key="to_modes", on_click=open_stage, args=(3, "三模式对比"), width="stretch"
        )
        with st.container(horizontal=True):
            st.button("查实验资料", on_click=go_chat, key="ask_result", width="stretch")
            st.button("换一张图", on_click=change_picture, key="new_picture", width="stretch")
        with st.expander("下载分割结果"):
            data = BytesIO()
            overlay.save(data, format="PNG")
            with st.container(horizontal=True):
                download_image("血管叠加图", data.getvalue(), "overlay")
                download_image("二值掩膜", mask.read_bytes(), "mask")
                download_image("概率图", prob.read_bytes(), "probability")


def log_page():
    st.subheader("本次会话的分割记录")
    if not state.runs:
        st.caption("完成一次分割后，这里会列出图片、模式、阈值和结果。")
        st.button("返回图像分割", on_click=open_stage, args=(state.stage,))
        return
    st.caption("最近 20 次单图分割，按最新在前排列。刷新页面会清空这份列表。")
    rows = [
        {
            "图片": item["file"],
            "分割模式": item["mode"],
            "阈值": round(item["threshold"], 4),
            "预测占比 %": round(item["percent"], 2),
            "推理 ms": round(item["elapsed"] * 1000, 1),
            "设备": item["device"],
        }
        for item in state.runs
    ]
    st.dataframe(rows, hide_index=True, width="stretch")
    with st.expander("查看本地文件位置"):
        for item in state.runs:
            st.text(
                f"{item['file']} · {item['mode']} · {item['threshold']:.2f}\n{item['mask']}\n{item['probability']}"
            )
    st.button("返回图像分割", on_click=open_stage, args=(state.stage,))


def prepare_gold():
    state.pop("manual_comparison_result", None)
    state.pop("manual_comparison_error", None)
    try:
        comparison = compare_prediction_to_manual(
            input_image_bytes=image_bytes,
            prediction_path=result["prediction_path"],
            manual_label_bytes=manual_label_bytes,
            fov_mask_path=result.get("fov_mask_path") if result["fov_mask_applied"] else None,
        )
        comparison.update(
            model_id=mode,
            input_hash=upload_hash,
            manual_label_hash=manual_label_hash,
            prediction_hash=sha256(Path(result["prediction_path"]).read_bytes()).hexdigest(),
            input_filename=uploaded_file.name,
            manual_label_filename=manual_label_file.name,
            threshold_used=result["threshold_used"],
        )
        comparison.update(persist_comparison_result(comparison, result, manual_label_file.name))
        state.manual_comparison_result = comparison
    except (OSError, ValueError, RuntimeError) as exc:
        state.manual_comparison_error = str(exc)


def gold_page():
    if manual_label_file is None:
        st.caption(
            "请核对原图、方向与裁剪，上传对应的黑底白线金标后自动计分。视野掩膜不能当作血管金标。"
        )
        gold = matching_gold()
        if gold:
            st.button(
                f"使用配套标注 {gold.name}",
                type="primary",
                on_click=choose_label,
                args=(local_file(gold),),
                key="paired_label",
            )
            st.caption("已按文件内容匹配本机 DRIVE 训练图，分数仅供学习。也可以自行上传其他标注。")
        st.file_uploader(
            "上传人工血管金标",
            type=["png", "tif", "tiff", "gif"],
            key="gold_upload",
            on_change=take_upload,
            args=("gold_upload", choose_label),
        )
        return
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        st.text(f"金标 · {manual_label_file.name}")
        st.button("更换或移除标注", type="tertiary", on_click=choose_label, key="clear_gold")
    if manual_label_error:
        st.error("无法读取人工标注，请更换文件。")
        return
    if manual_label_size != image.size:
        st.error(
            f"尺寸不匹配。原图 {image.width} × {image.height}，标注 {manual_label_size[0]} × {manual_label_size[1]}。请使用对应原图的标注。"
        )
        return
    if not state.get("manual_comparison_result") and not state.get("manual_comparison_error"):
        prepare_gold()
    if state.get("manual_comparison_error"):
        st.error(state.manual_comparison_error)
        return
    comparison = state.manual_comparison_result
    path = Path(result["prediction_path"])
    if not path.is_file() or comparison["prediction_hash"] != sha256(path.read_bytes()).hexdigest():
        st.error("预测文件发生变化，请重新选图。")
        st.button("重新选图", on_click=change_picture)
        return
    stats(
        [
            (title, f"{comparison[key]:.4f}")
            for key, title in [
                ("dice", "Dice"),
                ("iou", "IoU"),
                ("sensitivity", "灵敏度"),
                ("precision", "精确率"),
            ]
        ]
    )
    if matching_gold():
        st.caption("DRIVE 训练集示例，仅作单图学习。请勿当作独立测试成绩。")
    stats(
        [
            ("细血管中心线召回", fmt(comparison["thin_recall"])),
            ("粗血管中心线召回", fmt(comparison["thick_recall"])),
        ]
    )
    st.caption(
        f"金标中心线到背景的距离 ≤2 像素划为细血管，覆盖 {comparison['thin_hits']}/{comparison['thin_points']} 点。其余为粗血管，覆盖 {comparison['thick_hits']}/{comparison['thick_points']} 点。无对应中心线时不计分。"
    )
    st.caption("绿色为重合，红色为误检，蓝色为漏检。")
    st.markdown(
        f"误检 **{comparison['fp']:,}** 像素 · 漏检 **{comparison['fn']:,}** 像素 · "
        + ("仅统计有效视野" if comparison["fov_mask_applied"] else "按全图统计")
    )
    with st.expander("并排查看原图、预测、金标和差异", expanded=True), st.container(key="goldgrid"):
        for col, data, title in zip(
            st.columns(4),
            [
                image,
                comparison["prediction_mask_png"],
                comparison["manual_mask_png"],
                comparison["error_overlay_png"],
            ],
            ["原图", "AI 预测", "人工金标", "差异"],
        ):
            col.image(data, caption=title, width="stretch")
        st.caption(
            f"正确血管 TP {comparison['tp']:,} · 正确背景 TN {comparison['tn']:,} · 特异度 {comparison['specificity']:.4f}"
        )
        st.caption(
            f"预测占比 {comparison['predicted_vessel_percent']:.2f}% · 金标占比 {comparison['manual_vessel_percent']:.2f}% · 忽略视野外金标 {comparison['ignored_manual_vessel_pixels_outside_fov']} 像素"
        )
        st.caption("Dice = 2TP / (2TP + FP + FN)")
        if st.toggle("放大查看误检和漏检"):
            st.image(comparison["error_overlay_png"], width=650)
        with st.container(horizontal=True):
            download_image("下载差异图", comparison["error_overlay_png"], "differences")
            st.download_button(
                "下载指标 JSON",
                Path(comparison["report_path"]).read_bytes(),
                file_name="comparison.json",
                mime="application/json",
                on_click="ignore",
            )


st.html(PROJECT_ROOT / "workspace.css")
st.html("""
<div class="mast">
<span class="eye-mark" aria-hidden="true"></span>
<div><small>RETINA LAB</small><h1>眼底血管分割实验学习助手</h1></div>
<span class="local">● &nbsp;实验档案</span></div>
""")
page = st.segmented_control(
    "工作区",
    PAGES,
    default=VERSIONS,
    required=True,
    width="stretch",
    key="workspace",
    label_visibility="collapsed",
)
uploaded_file = state.get("photo")
manual_label_file = state.get("label")
mode = state.mode
threshold = versions()[mode]["threshold"]
weights_ready = available(mode)
image = None
image_error = None
image_format = None
original_mode = None
image_check = None
image_bytes = None
upload_hash = None

if page == ANALYSIS and uploaded_file is not None:
    try:
        image_bytes = uploaded_file.getvalue()
        upload_hash = sha256(image_bytes).hexdigest()
        with Image.open(BytesIO(image_bytes), formats=["TIFF", "JPEG", "PNG"]) as opened_image:
            if opened_image.width * opened_image.height > 16000000:
                raise ValueError("图像大于 1600 万像素。")
            image_format = opened_image.format
            original_mode = opened_image.mode
            opened_image.load()
            image = opened_image.convert("RGB")
        image_check = inspect_image(image, original_mode)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
        image_error = str(error)

manual_label_bytes = None
manual_label_hash = None
manual_label_image = None
manual_label_error = None
manual_label_size = None
if page == ANALYSIS and manual_label_file is not None:
    try:
        manual_label_bytes = manual_label_file.getvalue()
        manual_label_hash = sha256(manual_label_bytes).hexdigest()
        with Image.open(BytesIO(manual_label_bytes), formats=["GIF", "TIFF", "PNG"]) as opened_label:
            if opened_label.width * opened_label.height > 16000000:
                raise ValueError("标注大于 1600 万像素。")
            opened_label.load()
            manual_label_size = opened_label.size
            manual_label_image = opened_label.convert("L")
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as error:
        manual_label_error = str(error)
signature = (upload_hash, manual_label_hash, threshold)
if page == ANALYSIS and st.session_state.get("compare_signature") != signature:
    st.session_state.pop("mode_results", None)
    st.session_state["compare_signature"] = signature
if page == ANALYSIS and st.session_state.get("active_segment") != (upload_hash, mode, threshold):
    for key in (
        "segment_result",
        "manual_comparison_result",
        "segment_error",
        "manual_comparison_error",
    ):
        st.session_state.pop(key, None)
    st.session_state["active_segment"] = (upload_hash, mode, threshold)
can_segment = (
    uploaded_file is not None
    and image_error is None
    and image_check is not None
    and not image_check["blockers"]
    and weights_ready
)


result = state.get("segment_result")
if state.stage > 1 and not result:
    state.stage = 1 if uploaded_file else 0

if page == ANALYSIS:
    show_steps()
    if state.stage == 0:
        select_image()
    elif state.stage == 1:
        start_prediction()
    elif state.stage == 2:
        result_page()
    else:
        with st.container(
            horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"
        ):
            st.button(
                "返回分割结果",
                on_click=open_stage,
                args=(2,),
                icon=":material/arrow_back:",
                type="tertiary",
            )
            st.text(f"{uploaded_file.name} · {mode} · 阈值 {threshold:.2f}")
        if "check_view" not in state:
            state.check_view = state.get("last_check", "金标对比")
        check_view = st.segmented_control(
            "选择对比方式",
            ["金标对比", "三模式对比"],
            required=True,
            key="check_view",
            label_visibility="collapsed",
        )
        state.last_check = check_view
        if check_view == "金标对比":
            gold_page()
        else:
            modes_page()
elif page == LOG:
    history_page()
    log_page()
elif page == VERSIONS:
    version_page()
elif page == EXPERIMENTS:
    experiments_page()
elif page == PATH:
    path_page()
st.caption("仅用于算法学习与实验对比，不用于医学诊断。")
