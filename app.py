"""Local retinal-vessel segmentation and Agent UI (Streamlit)."""

from html import escape
from drive_protocol import THRESHOLD
from hashlib import sha256
import json
from io import BytesIO
import os
from pathlib import Path
from socket import create_connection
from uuid import uuid4
from model_modes import MODES, latest_run, predict, compare_modes

import streamlit as st
from PIL import Image, ImageChops, ImageStat, UnidentifiedImageError

from comparison import compare_prediction_to_manual
from llm_client import (
    DEFAULT_BASE_URL,
    DEFAULT_LOCAL_BASE_URL,
    DEFAULT_LOCAL_MODEL,
    DEFAULT_MODEL,
)
from ui_agent import run_chat_turn, guided_comparison

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
WEIGHTS_PATH = PROJECT_ROOT / "best_metric_model_segmentation2d_dict.pth"
DRIVE_IMAGE_DIRS = (
    PROJECT_ROOT / "data" / "DRIVE" / "test" / "images",
    PROJECT_ROOT / "data" / "DRIVE" / "training" / "images",
)


def local_qwen_is_running():
    """Check whether the local Qwen server is listening on its loopback port."""
    try:
        with create_connection(("127.0.0.1", 8081), timeout=0.5):
            return True
    except OSError:
        return False


def inspect_image(image, original_mode):
    """Run basic input checks; these checks do not identify retinal anatomy."""
    width, height = image.size
    warnings = []
    blockers = []

    if width < 64 or height < 64:
        blockers.append("图像任一边小于 64 像素，信息量太少，暂不建议分割。")
    elif width < 512 or height < 512:
        warnings.append("图像至少一边小于 512 像素；模型会放大到 512×512，细小血管可能丢失。")

    aspect_ratio = width / height
    if aspect_ratio < 0.80 or aspect_ratio > 1.25:
        warnings.append("宽高比例明显偏离 DRIVE 近方形图像；当前模型会缩放到 512×512，可能产生拉伸。")

    if original_mode in {"1", "L", "I", "F"}:
        warnings.append("原图是灰度图；模型训练输入是 RGB 彩色眼底图，程序会转成 RGB 后再处理。")
    else:
        red, green, blue = image.split()
        same_channels = (
            ImageChops.difference(red, green).getbbox() is None
            and ImageChops.difference(green, blue).getbbox() is None
        )
        if same_channels:
            warnings.append("三个颜色通道几乎相同，图像看起来接近灰度；与训练用彩色图有差异。")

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


def run_local_segmentation(upload_bytes, filename, threshold):
    return predict(
        upload_bytes,
        find_exact_drive_image(upload_bytes),
        mode,
        release,
        threshold,
        session_dir / uuid4().hex / mode,
    )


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


def make_comparison_context(comparison, segmentation_result, current_upload_hash, current_label_hash):
    """Build text-only facts for the Agent, rejecting stale comparisons."""
    if comparison is None:
        return "当前还没有人工金标对比结果。"

    if (
        segmentation_result is None
        or current_upload_hash != segmentation_result.get("upload_hash")
        or comparison.get("input_hash") != current_upload_hash
        or current_label_hash != comparison.get("manual_label_hash")
    ):
        return "存在旧的金标对比结果，但它与当前图像、预测或金标不匹配；不要引用旧分数。"

    prediction_path = Path(segmentation_result["prediction_path"])
    if not prediction_path.is_file():
        return "金标对比所用的预测文件已不存在；请重新分割并计算对比。"
    current_prediction_hash = sha256(prediction_path.read_bytes()).hexdigest()
    if current_prediction_hash != comparison.get("prediction_hash"):
        return "预测图已改变，旧的金标对比结果已过期；请重新计算对比。"

    return (
        f"图像：{segmentation_result.get('mode', '原始')}模式，{comparison['input_filename']}；人工金标："
        f"{comparison['manual_label_filename']}；阈值："
        f"{comparison['threshold_used']:.2f}；只在 FOV 内统计："
        f"{'是' if comparison['fov_mask_applied'] else '否'}。"
        f" TP={comparison['tp']}，FP={comparison['fp']}，"
        f"FN={comparison['fn']}，TN={comparison['tn']}。"
        f" Dice={comparison['dice']:.4f}，IoU={comparison['iou']:.4f}，"
        f"敏感度={comparison['sensitivity']:.4f}，"
        f"精确率={comparison['precision']:.4f}，"
        f"特异度={comparison['specificity']:.4f}。"
        f"预测血管面积占有效视野 {comparison['predicted_vessel_percent']:.2f}%，"
        f"人工标注血管面积占有效视野 {comparison['manual_vessel_percent']:.2f}%。"
        f"视野外被忽略的人工标注血管像素数："
        f"{comparison['ignored_manual_vessel_pixels_outside_fov']}。"
        "这些是统计差异，不包含图像像素；原因只能作为待核查假设。"
    )


def show_evidence(entry):
    if "retrieval" not in entry:
        return
    search = entry["retrieval"]
    method = search["method"]
    if method == "cached":
        method = "混合检索与重排" if search["cache"] != "关闭" else "项目资料"
    st.caption(f"{entry['route']} · {method} · 检索 {search['ms']:.1f} ms · 缓存{search['cache']}")
    if entry.get("sources"):
        with st.expander(f"核对原文与出处（{len(entry['sources'])} 段）"):
            for n, doc in enumerate(entry["sources"], 1):
                st.markdown(f"**[{n}] {doc['title']}**")
                st.caption(doc["id"] + " · " + doc["source"])
                st.text(doc["text"])


def render_chat_entry(entry):
    """Render one saved text-only chat item."""
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])
        show_evidence(entry)
        if entry.get("model_used"):
            st.caption(f"对话模型：{entry['model_used']}")
        if entry.get("tool_summary"):
            st.info(entry["tool_summary"])


st.set_page_config(
    page_title="眼底血管分割学习助手",
    page_icon="🩺",
    layout="wide",
)


state = st.session_state
ANALYSIS, CHAT, EVALUATION, LOG = "图像分割", "Agent 对话", "模型评价", "运行记录"
PAGES = (ANALYSIS, CHAT, EVALUATION, LOG)
STEPS = ("选择图片", "预览设置", "查看结果", "对比验证")
IMAGE_CHAT, KNOWLEDGE = "图片与工具", "项目知识库（RAG）"
state.setdefault("stage", 0)
state.setdefault("mode", MODES[0] if WEIGHTS_PATH.is_file() else MODES[1])
state.setdefault("threshold", THRESHOLD)
state.setdefault("runs", [])
GOLD_QUESTION = "根据金标对比解释误检和漏检，区分事实与可能原因"
MODES_QUESTION = "解释三模式对比"
RESULT_QUESTION = "解释当前分割结果，不重新分割"
release = latest_run()
session_dir = OUTPUT_DIR / "ui" / state.setdefault("session_id", uuid4().hex)
# A widget disappears on other pages. Keep the connection settings within this session only.
for name in (
    "agent_backend_selection",
    "bridge_model",
    "bridge_url",
    "zhiqiao_api_key_input",
    "chat_mode",
    "rag_generate_local",
    "rag_generate_zhiqiao",
):
    if name in state:
        state[name] = state[name]


def clear_scores():
    for key in ("manual_comparison_result", "manual_comparison_error", "mode_results"):
        state.pop(key, None)


def clear_prediction():
    clear_scores()
    state.pop("segment_result", None)
    state.pop("segment_error", None)


def open_stage(step, view="金标对比"):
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
    state.workspace = ANALYSIS


def choose_picture(file):
    change_picture()
    state.photo = file
    state.stage = 1


def choose_label(file=None):
    clear_scores()
    state.label = file


def go_chat(topic):
    state.workspace = CHAT
    state.chat_mode = topic


def explain(question):
    go_chat(IMAGE_CHAT)
    # Only the local backend may start without the cloud usage notice.
    if state.get("agent_backend_selection", "本地 Qwen") == "本地 Qwen":
        state.pending_local = question


def explain_button(question, key):
    local = state.get("agent_backend_selection", "本地 Qwen") == "本地 Qwen"
    title = ("让本地千问解释" if local else "去智桥对话确认解释") + (
        "误检与漏检" if key == "explain_gold" else "三模式差异"
    )
    st.button(title, key=key, on_click=explain, args=(question,))


def remember(run):
    clear_scores()
    state.threshold = run["threshold"]
    state.active_segment = (upload_hash, mode, state.threshold, release)
    state.segment_result = dict(
        **run,
        upload_hash=upload_hash,
        input_bytes=image_bytes,
        input_filename=uploaded_file.name,
        threshold_used=state.threshold,
    )
    state.stage = 2
    state.runs.insert(
        0,
        dict(
            file=uploaded_file.name,
            mode=mode,
            threshold=state.threshold,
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
        st.caption("支持 TIFF、PNG、JPG · 在本机处理，无需 API 密钥")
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
        "只想查实验或学习概念？打开项目知识库",
        type="tertiary",
        on_click=go_chat,
        args=(KNOWLEDGE,),
        icon=":material/menu_book:",
        key="read_notes",
    )


def preview_settings():
    if image_error or image is None:
        st.error("无法读取这张图片，请选择完整的 TIFF、PNG 或 JPG 文件。")
        st.button("重新选图", on_click=change_picture)
        return
    left, right = st.columns([1, 1])
    with left, st.container(key="preview"):
        with st.container(
            horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"
        ):
            st.markdown("**原图预览**")
            st.button("重新选图", key="change_preview", type="tertiary", on_click=change_picture)
        with st.container(horizontal=True, horizontal_alignment="center"):
            st.image(image, width=320)
        st.caption(
            f"{uploaded_file.name} · {image.width} × {image.height} · {original_mode} · {image_format}"
        )
    with right, st.container(key="config"):
        st.subheader("确认分割设置")
        for message in image_check["blockers"]:
            st.error(message)
        for message in image_check["warnings"]:
            st.warning(message)
        if not image_check["blockers"] and not image_check["warnings"]:
            st.caption("图像基础检查通过，可直接使用默认设置。")
        st.radio(
            "分割模式",
            MODES,
            label_visibility="collapsed",
            index=MODES.index(mode),
            horizontal=True,
            key="mode_choice",
            on_change=update_settings,
        )
        st.caption(
            {
                "原始": "历史 U-Net · 512 × 512，便于复现基线。",
                "快速": "B14 单模型 · 592 × 592，使用种子 123。",
                "集成": "B14 三模型 · 592 × 592，取平均概率。",
            }[mode]
        )
        with st.expander(f"调节阈值 · 当前 {threshold:.2f}"):
            st.slider(
                "血管判定阈值",
                0.01,
                0.99,
                value=threshold,
                step=0.01,
                key="cutoff",
                on_change=update_settings,
                help="每个像素达到这个概率就标为血管。单图调整不改变批量评价。",
            )
            if threshold != THRESHOLD:
                st.button("恢复默认阈值 0.35", type="tertiary", on_click=reset_cutoff)
        if not weights_ready:
            st.warning("缺少所选模式的权重。请切换模式或检查本机模型目录。")
        if st.button(
            "开始分割",
            type="primary",
            disabled=not can_segment,
            key="run_segmentation",
            icon=":material/play_arrow:",
            width="stretch",
        ):
            try:
                with st.spinner("本机 U-Net 正在提取血管…"):
                    remember(run_local_segmentation(image_bytes, uploaded_file.name, threshold))
            except Exception as error:
                st.error(f"分割未完成，请检查模型和图像。{error}")
            else:
                st.rerun()
        if result:
            st.button("返回已有结果", on_click=open_stage, args=(2,))
        st.caption("分割在本机完成。基础检查无法确认照片内容。")


def update_settings():
    state.mode = state.mode_choice
    state.threshold = state.cutoff


def reset_cutoff():
    state.cutoff = state.threshold = THRESHOLD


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
    st.subheader("同图比较 · 原始 / 快速 / 集成")
    st.caption(f"共用阈值 {threshold:.2f} · 快速使用 B14 种子 123 · 集成使用三个种子的平均概率")
    st.caption("B14 已用 DRIVE 21–40 号图训练，这些图只适合演示。")
    if manual_label_file:
        st.caption(f"使用当前金标 {manual_label_file.name}。可到「金标对比」更换或移除。")
    else:
        st.caption("当前只比较预测和速度。若要计算 Dice，请先在「金标对比」添加标注。")
    ready = (
        can_segment
        and release is not None
        and WEIGHTS_PATH.is_file()
        and not manual_label_error
        and (not manual_label_bytes or manual_label_size == image.size)
    )
    if not release or not WEIGHTS_PATH.is_file():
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
                    release,
                    threshold,
                    session_dir / "compare",
                )
        except Exception as exc:
            st.error(f"对比失败，请检查权重和标注。{exc}")
    if "mode_results" in st.session_state:
        rows, pictures = st.session_state["mode_results"]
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
        explain_button(MODES_QUESTION, "explain_modes")


def result_page():
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
        st.subheader("分割结果")
        st.button("调整设置", key="adjust", icon=":material/tune:", on_click=open_stage, args=(1,))
    mask = Path(result["prediction_path"])
    prob = Path(result["probability_path"])
    if not mask.is_file() or not prob.is_file():
        st.error("结果文件已移动。请返回设置重新分割。")
        return
    st.caption(
        f"{uploaded_file.name} · {mode}模式 · 阈值 {threshold:.2f} · "
        f"{result['device'].upper()} · 推理 {result['elapsed_seconds']*1000:.1f} ms"
    )
    figure, controls = st.columns([1.16, 1])
    with figure, st.container(key="report"):
        with Image.open(mask) as opened:
            prediction = opened.convert("L")
        with Image.open(prob) as opened:
            probability = opened.convert("L")
        selection = st.segmented_control(
            "查看图层",
            ["血管叠加", "二值掩膜", "概率图", "原图"],
            required=True,
            default="血管叠加",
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
            st.button(
                "问 Agent", on_click=go_chat, args=(IMAGE_CHAT,), key="ask_result", width="stretch"
            )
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
        st.caption("人工金标是人工画出的血管图。选择与原图同尺寸、同方向的黑底白线标注。")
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
    if not state.get("manual_comparison_result"):
        with st.container(horizontal=True, wrap=False, horizontal_alignment="center"):
            st.image(image, width=176, caption="当前原图")
            st.image(manual_label_image, width=176, caption="人工标注")
        st.caption("请确认图像来源和方向一致。请勿将白色圆形的视野掩膜当作血管标注。")
        if st.button("计算 Dice 并生成差异图", key="run_manual_comparison", type="primary"):
            prepare_gold()
            if not state.get("manual_comparison_error"):
                st.rerun()
    if state.get("manual_comparison_error"):
        st.error(state.manual_comparison_error)
    comparison = state.get("manual_comparison_result")
    if not comparison:
        return
    if not make_comparison_context(comparison, result, upload_hash, manual_label_hash).startswith(
        "图像："
    ):
        st.warning("预测或标注已变化，需重新计算。")
        st.button("重新计算", on_click=prepare_gold)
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
    st.caption("绿色为重合，红色为误检，蓝色为漏检。")
    with st.container(horizontal=True, horizontal_alignment="center"):
        st.image(comparison["error_overlay_png"], width=410)
    st.markdown(
        f"误检 **{comparison['fp']:,}** 像素 · 漏检 **{comparison['fn']:,}** 像素 · "
        + ("仅统计有效视野" if comparison["fov_mask_applied"] else "按全图统计")
    )
    with st.expander("并排查看原图、预测、金标和差异"):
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
        with st.container(horizontal=True):
            download_image("下载差异图", comparison["error_overlay_png"], "differences")
            st.download_button(
                "下载指标 JSON",
                Path(comparison["report_path"]).read_bytes(),
                file_name="comparison.json",
                mime="application/json",
                on_click="ignore",
            )
    explain_button(GOLD_QUESTION, "explain_gold")


st.html(PROJECT_ROOT / "workspace.css")
st.html("""
<div class="mast">
<span class="eye-mark" aria-hidden="true"></span>
<div><small>RETINA LAB</small><h1>眼底血管分割学习助手</h1></div>
<span class="local">● &nbsp;本机分割</span></div>
""")
page = st.segmented_control(
    "工作区",
    PAGES,
    default=ANALYSIS,
    required=True,
    width="stretch",
    key="workspace",
    label_visibility="collapsed",
)
uploaded_file = state.get("photo")
manual_label_file = state.get("label")
mode, threshold = state.mode, state.threshold
weights_ready = WEIGHTS_PATH.is_file() if mode == "原始" else release is not None
image = None
image_error = None
image_format = None
original_mode = None
image_check = None
image_bytes = None
upload_hash = None

if uploaded_file is not None:
    try:
        image_bytes = uploaded_file.getvalue()
        upload_hash = sha256(image_bytes).hexdigest()
        with Image.open(BytesIO(image_bytes)) as opened_image:
            image_format = opened_image.format
            original_mode = opened_image.mode
            opened_image.load()
            image = opened_image.convert("RGB")
        image_check = inspect_image(image, original_mode)
    except (UnidentifiedImageError, OSError, ValueError) as error:
        image_error = str(error)

manual_label_bytes = None
manual_label_hash = None
manual_label_image = None
manual_label_error = None
manual_label_size = None
if manual_label_file is not None:
    try:
        manual_label_bytes = manual_label_file.getvalue()
        manual_label_hash = sha256(manual_label_bytes).hexdigest()
        with Image.open(BytesIO(manual_label_bytes)) as opened_label:
            opened_label.load()
            manual_label_size = opened_label.size
            manual_label_image = opened_label.convert("L")
    except (UnidentifiedImageError, OSError, ValueError) as error:
        manual_label_error = str(error)
signature = (upload_hash, manual_label_hash, threshold, release)
if st.session_state.get("compare_signature") != signature:
    st.session_state.pop("mode_results", None)
    st.session_state["compare_signature"] = signature
if st.session_state.get("active_segment") != (upload_hash, mode, threshold, release):
    for key in (
        "segment_result",
        "manual_comparison_result",
        "segment_error",
        "manual_comparison_error",
    ):
        st.session_state.pop(key, None)
    st.session_state["active_segment"] = (upload_hash, mode, threshold, release)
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
        preview_settings()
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
            st.caption(f"{uploaded_file.name} · {mode}模式 · 阈值 {threshold:.2f}")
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
    log_page()
elif page == CHAT:
    if "chat_mode" not in state:
        state.chat_mode = IMAGE_CHAT if uploaded_file else KNOWLEDGE
    use_rag = (
        st.radio(
            "选择问答方式",
            (IMAGE_CHAT, KNOWLEDGE),
            horizontal=True,
            key="chat_mode",
            label_visibility="collapsed",
        )
        == KNOWLEDGE
    )
    if not use_rag:
        if not uploaded_file:
            st.caption("这里可以让 Agent 分割图片或解释结果。请先选一张图片。")
            st.button("去选图", on_click=open_stage, args=(0,))
        else:
            st.caption(f"当前图片 · {uploaded_file.name} · {mode}模式 · 阈值 {threshold:.2f}")
            if result:
                with st.container(horizontal=True):
                    st.button("查看分割结果", on_click=open_stage, args=(2,), key="chat_back")
                    if state.get("manual_comparison_result"):
                        st.button("查看金标对比", on_click=open_stage, args=(3,), key="chat_gold")
                    if state.get("mode_results"):
                        st.button(
                            "查看三模式对比",
                            on_click=open_stage,
                            args=(3, "三模式对比"),
                            key="chat_modes",
                        )
    agent_backend_label = st.radio(
        "Agent 模型后端", ["本地 Qwen", "智桥 API"], horizontal=True, key="agent_backend_selection"
    )
    using_local_qwen = agent_backend_label == "本地 Qwen"
    agent_provider = "local" if using_local_qwen else "zhiqiao"
    backend_name = agent_backend_label
    if using_local_qwen:
        model_id, base_url, api_key = DEFAULT_LOCAL_MODEL, DEFAULT_LOCAL_BASE_URL, None
        backend_ready = local_qwen_is_running()
        if not backend_ready:
            st.caption("本地千问未启动，可运行 start_local_qwen.ps1。知识库仍可直接查原文。")
    else:
        api_key = (
            st.text_input(
                "智桥 API Key",
                type="password",
                key="zhiqiao_api_key_input",
                help="请勿把密钥发送到聊天框。",
            ).strip()
            or None
        )
        with st.expander("智桥连接设置"):
            model_id = (
                st.text_input(
                    "智桥模型 ID",
                    value=(
                        None if "bridge_model" in state else os.getenv("ZHIQIAO_MODEL", DEFAULT_MODEL)
                    ),
                    key="bridge_model",
                ).strip()
                or DEFAULT_MODEL
            )
            base_url = (
                st.text_input(
                    "智桥 Base URL",
                    value=(
                        None
                        if "bridge_url" in state
                        else os.getenv("ZHIQIAO_BASE_URL", DEFAULT_BASE_URL)
                    ),
                    key="bridge_url",
                ).strip()
                or DEFAULT_BASE_URL
            )
        backend_ready = bool(api_key or os.getenv("ZHIQIAO_API_KEY") or os.getenv("OPENAI_API_KEY"))
    chat_history_key = (
        f"photo_history_{agent_provider}_{mode}_{upload_hash}_{manual_label_hash}_{threshold}"
    )
    if use_rag:
        chat_history_key = "rag_history_" + agent_provider
        st.caption("每次只检索当前问题。可直接问 B0–B15 实验或分割概念，无需图片。")
        key = "rag_generate_" + agent_provider
        use_llm = st.checkbox(
            f"用{backend_name}整理资料",
            value=key not in state and using_local_qwen and backend_ready,
            disabled=not backend_ready,
            key="rag_generate_" + agent_provider,
        )
        if not using_local_qwen:
            st.caption("勾选后可能把当前问题和最多三段资料发给智桥，消耗 API 额度。")
    elif not using_local_qwen:
        st.caption("智桥会收到文字、文件名和结果摘要，使用 API 额度。图片像素留在本机。")
    else:
        st.caption("千问只接收文字和结果摘要，图片在本地完成分割。")
    suggestions = []
    if use_rag:
        suggestions = ["B11 单次验证和五折验证的 Dice 分别是多少", "Dice 与 IoU 有什么区别"]
    elif uploaded_file and backend_ready:
        if state.get("manual_comparison_result"):
            suggestions.append(GOLD_QUESTION)
        if state.get("mode_results"):
            suggestions.append(MODES_QUESTION)
        suggestions.append(RESULT_QUESTION if result else "分割这张图片")
    pending = state.pop("pending_local", None)
    prompt = pending if using_local_qwen and backend_ready and pending in suggestions else None
    if suggestions:
        st.caption(
            "点击问题直接发送"
            + ("，可能使用智桥额度" if not using_local_qwen and (not use_rag or use_llm) else "")
        )
        with st.container(horizontal=True):
            for i, q in enumerate(suggestions):
                if st.button(q, key=f"suggest_{int(use_rag)}_{i}_{agent_provider}"):
                    prompt = q
    chat_history = st.session_state.setdefault(chat_history_key, [])
    if chat_history and st.button("清空对话", key=f"clear_agent_chat_{agent_provider}"):
        st.session_state[chat_history_key] = []
    chat_history = st.session_state[chat_history_key]
    for chat_entry in chat_history:
        render_chat_entry(chat_entry)

    typed = st.chat_input(
        (
            "输入实验编号或分割概念，例如 B2 怎么做数据增强"
            if use_rag
            else "问项目问题，或要求分割当前选中的图片"
        ),
        max_chars=400 if use_rag else None,
    )
    prompt = typed or prompt
    if prompt:
        history_for_request = list(chat_history)
        user_entry = {"role": "user", "content": prompt}
        chat_history.append(user_entry)
        render_chat_entry(user_entry)

        assistant_entry = {"role": "assistant", "content": ""}
        with st.chat_message("assistant"):
            if use_rag:
                try:
                    from rag_chat import answer_question

                    settings = None
                    if use_llm and backend_ready:
                        settings = dict(
                            provider=agent_provider, model=model_id, api_key=api_key, base_url=base_url
                        )
                    with st.spinner("正在检索并核对实验资料…"):
                        result = answer_question(prompt, settings=settings)
                    assistant_entry.update(result)
                    answer = result["content"]
                    st.markdown(answer)
                    show_evidence(assistant_entry)
                    if result["route"] == "模型回答":
                        assistant_entry["model_used"] = model_id
                        st.caption(f"对话模型：{model_id}")
                except ImportError:
                    answer = "请先在项目虚拟环境中安装 requirements-rag.txt 中的检索依赖。"
                    st.error(answer)
                except (OSError, ValueError, RuntimeError) as error:
                    answer = (
                        f"知识库暂不可用（{type(error).__name__}）。请核对知识库文件和本地检索模型。"
                    )
                    st.error(answer)
            elif not backend_ready:
                if using_local_qwen:
                    answer = (
                        "本地 Qwen 服务没有启动。请先在项目目录运行 "
                        "start_local_qwen.ps1，然后再发送问题。"
                    )
                else:
                    answer = (
                        "请先在上方输入智桥 API Key。输入框会遮挡密钥，" "不要把密钥粘贴到聊天消息里。"
                    )
                st.error(answer)
            else:
                if uploaded_file is None:
                    image_context = "当前没有上传图片。"
                elif image_error is not None:
                    image_context = f"上传文件无法读取：{image_error}"
                else:
                    image_context = (
                        f"上传文件名：{uploaded_file.name}；"
                        f"尺寸：{image_check['width']}×{image_check['height']}；"
                        f"基础检查：{image_check['status']}；"
                        f"是否允许本地分割：{'是' if can_segment else '否'}。"
                    )
                    if image_check["warnings"]:
                        image_context += " 风险提示：" + "；".join(image_check["warnings"])
                    if image_check["blockers"]:
                        image_context += " 阻止原因：" + "；".join(image_check["blockers"])

                def segment_selected_image(tool_threshold):
                    if not can_segment or uploaded_file is None or image_bytes is None:
                        raise RuntimeError("请先上传一张通过基础检查且存在模型权重的图片。")
                    return run_local_segmentation(
                        upload_bytes=image_bytes,
                        filename=uploaded_file.name,
                        threshold=tool_threshold,
                    )

                comparison_context = make_comparison_context(
                    st.session_state.get("manual_comparison_result"),
                    st.session_state.get("segment_result"),
                    upload_hash,
                    manual_label_hash,
                )

                image_context += f" 当前分割模式为{mode}。"
                if result:
                    image_context += (
                        f" 最近一次本机分割阈值 {threshold:.2f}，预测占比 "
                        f"{result['predicted_vessel_pixel_percent']:.2f}%，"
                        f"推理耗时 {result['elapsed_seconds']*1000:.1f} ms。"
                        "占比不能代表准确率。解释已有结果时不要再次调用工具。"
                    )
                if "mode_results" in st.session_state:
                    image_context += (
                        " 当前三模式对比（原始为历史模型，快速为种子123，集成为三模型概率平均，B14训练过DRIVE 21–40，单图不能证明泛化，"
                        "无金标不得推断准确率）"
                        + json.dumps(st.session_state["mode_results"][0], ensure_ascii=False)
                    )
                try:
                    with st.spinner(f"正在请求{backend_name}…"):
                        if prompt == GOLD_QUESTION and comparison_context.startswith("图像："):
                            turn_result = guided_comparison(
                                state.manual_comparison_result,
                                comparison_context,
                                provider=agent_provider,
                                model=model_id,
                                api_key=api_key,
                                base_url=base_url,
                            )
                        else:
                            turn_result = run_chat_turn(
                                history=history_for_request,
                                user_message=prompt,
                                provider=agent_provider,
                                model=model_id,
                                api_key=api_key,
                                base_url=base_url,
                                image_context=image_context,
                                comparison_context=comparison_context,
                                default_threshold=threshold,
                                segment_callback=segment_selected_image,
                                allow_tools=prompt
                                not in (GOLD_QUESTION, MODES_QUESTION, RESULT_QUESTION),
                            )
                    answer = turn_result["answer"]
                    assistant_entry["model_used"] = turn_result["model_used"]
                    tool_result = turn_result["tool_result"]
                    if tool_result is not None:
                        remember(tool_result)
                        assistant_entry["tool_summary"] = (
                            "本轮已调用本机 U-Net。"
                            f" 阈值 {tool_result['threshold']:.2f}，"
                            f"预测血管像素比例 "
                            f"{tool_result['predicted_vessel_pixel_percent']:.2f}%，"
                            f"推理 {tool_result['elapsed_seconds']*1000:.1f} 毫秒。"
                            " 详细图片请打开“分割结果”页。"
                        )
                    st.markdown(answer)
                    if assistant_entry.get("model_used"):
                        st.caption(f"对话模型：{assistant_entry['model_used']}")
                    if assistant_entry.get("tool_summary"):
                        st.info(assistant_entry["tool_summary"])
                except Exception as error:
                    answer = f"Agent 调用失败：{error}"
                    st.error(answer)

            assistant_entry["content"] = answer
        chat_history.append(assistant_entry)
        if assistant_entry.get("tool_summary"):
            next_key = f"photo_history_{agent_provider}_{mode}_{upload_hash}_{manual_label_hash}_{state.threshold}"
            if next_key != chat_history_key:
                state[next_key] = list(chat_history[-2:])
            st.rerun()
elif page == EVALUATION:
    st.subheader("原始模型评价（固定历史权重）")
    st.caption("此处单独评估历史模型。要比较 B14，请到「图像分割」完成分割后选「比较三种模式」。")
    st.warning(
        "这里只评价 DRIVE 训练集留出的 10 张验证图，并且只统计 FOV 视野内像素。"
        "本机 test 目录没有人工血管标注，因此这里不是独立测试成绩，也不是临床合格判断。"
    )
    st.write(
        "运行后会计算 Dice、IoU、敏感度、精确率、特异度和 Accuracy，"
        "同时扫描阈值并生成典型错误叠加图。预测血管像素比例仍只表示模型输出面积。"
    )

    if st.button("运行验证集多指标评价", key="run_multimetric_evaluation"):
        try:
            st.session_state["evaluation_error"] = None
            with st.spinner("正在评估 10 张验证图，计算多个阈值和指标…"):
                from evaluate_drive import evaluate_model

                evaluation_report = evaluate_model()
            st.session_state["evaluation_report"] = evaluation_report
        except Exception as error:
            st.session_state["evaluation_error"] = str(error)

    evaluation_error = st.session_state.get("evaluation_error")
    if evaluation_error:
        st.error(f"评价失败：{evaluation_error}")

    evaluation_report = st.session_state.get("evaluation_report")
    if not evaluation_report or "fixed_threshold" not in evaluation_report:
        st.info("点击上方按钮开始。此操作只运行本地模型，不调用智桥 API。")
    else:
        import pandas as pd

        st.success(
            f"完成：{evaluation_report['image_count']} 张验证图，"
            f"设备 {evaluation_report['device']}。"
        )
        st.caption(
            f"当前固定阈值是 {evaluation_report['fixed_threshold']:.2f}，"
            "阈值扫描仅供观察，正式比较始终使用固定阈值。"
        )

        fixed = evaluation_report["fixed_summary"]
        for column, (label, metric) in zip(
            st.columns(4),
            [
                ("Dice", "macro_dice"),
                ("IoU", "macro_iou"),
                ("灵敏度", "macro_sensitivity"),
                ("精确率", "macro_precision"),
            ],
        ):
            column.metric(label, f"{fixed[metric]:.4f}")
        st.caption("以上为固定阈值下的逐图平均值。下方曲线只用于观察阈值敏感性。")
        latency = evaluation_report["latency"]
        latency_a, latency_b, latency_c, latency_d = st.columns(4)
        latency_a.metric("模型载入", f"{latency['model_load_seconds']:.2f} 秒")
        latency_b.metric(
            "单图推理中位数",
            f"{latency['median_inference_seconds']:.3f} 秒",
        )
        latency_c.metric(
            "单图推理 P95",
            f"{latency['p95_inference_seconds']:.3f} 秒",
        )
        latency_d.metric(
            "推理速度",
            f"{latency['images_per_second_after_warmup']:.1f} 张/秒",
        )
        st.caption("推理速度在 CUDA 同步后测量；数据预处理和模型载入单独报告。")

        summary_df = pd.DataFrame(evaluation_report["summary_rows"])
        display_columns = [
            "threshold",
            "macro_dice",
            "std_dice",
            "macro_iou",
            "macro_sensitivity",
            "macro_precision",
            "macro_specificity",
            "macro_accuracy",
            "pooled_dice",
            "pooled_iou",
        ]
        st.markdown("#### 阈值与整体指标")
        st.dataframe(
            summary_df[display_columns],
            width="stretch",
            hide_index=True,
        )
        st.caption(
            "Macro 是先逐图算指标再平均，每张图权重相同；Pooled 是先合并像素计数再计算。"
            "Accuracy 受背景像素数量影响，不能单独用来判断模型。"
        )

        st.markdown("#### 指标随阈值变化")
        chart_columns = [
            "macro_dice",
            "macro_iou",
            "macro_sensitivity",
            "macro_precision",
        ]
        chart_df = summary_df.set_index("threshold")[chart_columns]
        st.line_chart(chart_df, width="stretch")

        fixed_threshold = evaluation_report["fixed_threshold"]
        selected_rows = [
            row
            for row in evaluation_report["per_image_rows"]
            if abs(row["threshold"] - fixed_threshold) < 1e-9
        ]
        selected_df = pd.DataFrame(selected_rows)
        per_image_columns = [
            "image_id",
            "dice",
            "iou",
            "sensitivity",
            "precision",
            "specificity",
            "accuracy",
            "ground_truth_vessel_percent",
            "predicted_vessel_percent",
        ]
        st.markdown("#### 每张图在固定阈值下的指标")
        st.dataframe(
            selected_df[per_image_columns],
            width="stretch",
            hide_index=True,
        )

        st.markdown("#### 典型错误图")
        st.caption(
            "绿色：预测正确的血管；红色：模型多画的区域；蓝色：模型漏掉的标注血管。"
            "图像之外不计入指标。"
        )
        category_labels = {
            "worst_dice": "Dice 最低",
            "median_dice": "Dice 中位",
            "best_dice": "Dice 最高",
        }
        error_columns = st.columns(3)
        for column, example in zip(error_columns, evaluation_report["error_examples"]):
            with Image.open(example["path"]) as opened_error_image:
                error_image = opened_error_image.copy()
            column.image(
                error_image,
                caption=(
                    f"{category_labels[example['category']]}："
                    f"{example['image_id']}，Dice {example['dice']:.3f}"
                ),
                width="stretch",
            )

        file_a, file_b, file_c = st.columns(3)
        file_a.download_button(
            "下载逐图指标 CSV",
            data=Path(evaluation_report["per_image_csv"]).read_bytes(),
            file_name="per_image_metrics.csv",
            mime="text/csv",
            width="stretch",
        )
        file_b.download_button(
            "下载阈值汇总 CSV",
            data=Path(evaluation_report["summary_csv"]).read_bytes(),
            file_name="threshold_summary.csv",
            mime="text/csv",
            width="stretch",
        )
        file_c.download_button(
            "下载评价说明 JSON",
            data=Path(evaluation_report["metadata_json"]).read_bytes(),
            file_name="evaluation_report.json",
            mime="application/json",
            width="stretch",
        )
        st.caption(f"报告同时保存在：{evaluation_report['output_dir']}")

st.caption("仅用于算法学习与实验对比，不用于医学诊断。")
