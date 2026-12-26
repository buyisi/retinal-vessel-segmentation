"""Local retinal-vessel segmentation and Agent UI (Streamlit)."""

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
from ui_agent import run_chat_turn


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
        warnings.append(
            "图像至少一边小于 512 像素；模型会放大到 512×512，细小血管可能丢失。"
        )

    aspect_ratio = width / height
    if aspect_ratio < 0.80 or aspect_ratio > 1.25:
        warnings.append(
            "宽高比例明显偏离 DRIVE 近方形图像；当前模型会缩放到 512×512，可能产生拉伸。"
        )

    if original_mode in {"1", "L", "I", "F"}:
        warnings.append(
            "原图是灰度图；模型训练输入是 RGB 彩色眼底图，程序会转成 RGB 后再处理。"
        )
    else:
        red, green, blue = image.split()
        same_channels = (
            ImageChops.difference(red, green).getbbox() is None
            and ImageChops.difference(green, blue).getbbox() is None
        )
        if same_channels:
            warnings.append(
                "三个颜色通道几乎相同，图像看起来接近灰度；与训练用彩色图有差异。"
            )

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
    return predict(upload_bytes, find_exact_drive_image(upload_bytes), mode, release, threshold,
                   session_dir / mode)


def persist_comparison_result(comparison, segmentation_result, label_name):
    """Save the latest masks, error overlay, and a small metrics report locally."""
    comparison_dir = OUTPUT_DIR / "comparison"
    comparison_dir.mkdir(parents=True, exist_ok=True)

    overlay_path = comparison_dir / "ui_latest_error_overlay.png"
    prediction_mask_path = comparison_dir / "ui_latest_prediction_binary.png"
    manual_mask_path = comparison_dir / "ui_latest_manual_binary.png"
    report_path = comparison_dir / "ui_latest_comparison.json"

    overlay_path.write_bytes(comparison["error_overlay_png"])
    prediction_mask_path.write_bytes(comparison["prediction_mask_png"])
    manual_mask_path.write_bytes(comparison["manual_mask_png"])

    report = {
        key: value
        for key, value in comparison.items()
        if not key.endswith("_png")
    }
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

st.title("眼底血管分割学习助手")
st.caption(
    "本机学习界面 · U-Net 在本机运行 · Agent 只接收文字和结果摘要"
)

st.sidebar.header("图片与运行设置")
uploaded_file = st.sidebar.file_uploader(
    "选择一张眼底图像",
    type=["tif", "tiff", "png", "jpg", "jpeg"],
    help="当前 U-Net 是用 DRIVE 彩色眼底照片训练的。",
)
manual_label_file = st.sidebar.file_uploader(
    "人工血管金标（可选）",
    type=["png", "tif", "tiff", "gif"],
    help="黑色为背景、白色为血管；必须对应当前图片，保持相同尺寸、方向和裁剪范围。",
    key="manual_vessel_label_upload",
)
release = latest_run()
session_dir = OUTPUT_DIR / "ui" / st.session_state.setdefault("session_id", uuid4().hex)
mode = st.sidebar.radio("分割模式", MODES, horizontal=True)
st.sidebar.caption({"原始": "历史 U-Net · 512 × 512", "快速": "B14 · 种子 123 · 592 × 592",
                    "集成": "B14 · 三模型概率平均 · 592 × 592"}[mode])
weights_ready = WEIGHTS_PATH.is_file() if mode == "原始" else release is not None
st.sidebar.subheader("Agent 模型")
agent_backend_label = st.sidebar.radio(
    "Agent 模型后端",
    options=["智桥 API", "本地 Qwen"],
    horizontal=True,
    key="agent_backend_selection",
)
agent_provider = "local" if agent_backend_label == "本地 Qwen" else "zhiqiao"
using_local_qwen = agent_provider == "local"

api_model_id = st.sidebar.text_input(
    "智桥模型 ID",
    value=os.getenv("ZHIQIAO_MODEL", DEFAULT_MODEL),
    disabled=using_local_qwen,
)
api_base_url = st.sidebar.text_input(
    "智桥 Base URL",
    value=os.getenv("ZHIQIAO_BASE_URL", DEFAULT_BASE_URL),
    disabled=using_local_qwen,
)
api_key_input = st.sidebar.text_input(
    "智桥 API Key（仅智桥模式需要，遮挡输入）",
    type="password",
    help=(
        "仅用于智桥模式，不会写入项目文件，也不要发到聊天框。"
        "本地 Qwen 模式不会读取或发送这个密钥。"
    ),
    disabled=using_local_qwen,
    key="zhiqiao_api_key_input",
)
api_key_available = bool(
    api_key_input.strip()
    or os.getenv("ZHIQIAO_API_KEY")
    or os.getenv("OPENAI_API_KEY")
)
if using_local_qwen:
    model_id = DEFAULT_LOCAL_MODEL
    base_url = DEFAULT_LOCAL_BASE_URL
    api_key = None
    local_qwen_ready = local_qwen_is_running()
else:
    model_id = api_model_id.strip() or DEFAULT_MODEL
    base_url = api_base_url.strip() or DEFAULT_BASE_URL
    api_key = api_key_input.strip() or None
    local_qwen_ready = False

backend_name = "本地 Qwen" if using_local_qwen else "智桥 API"
backend_ready = local_qwen_ready if using_local_qwen else api_key_available
chat_history_key = (
    "agent_chat_history_local" if using_local_qwen else "agent_chat_history"
)

threshold = st.sidebar.slider(
    "单图探索阈值（不影响批量评价）",
    min_value=0.05,
    max_value=0.95,
    value=THRESHOLD,
    step=0.05,
    help="模型输出每个像素是血管的概率；达到阈值后标为血管。",
)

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
    for key in ("segment_result", "manual_comparison_result", "segment_error", "manual_comparison_error"):
        st.session_state.pop(key, None)
    st.session_state["active_segment"] = (upload_hash, mode, threshold, release)
chat_history_key += f"_{mode}_{upload_hash}_{manual_label_hash}_{threshold}"
can_segment = (
    uploaded_file is not None
    and image_error is None
    and image_check is not None
    and not image_check["blockers"]
    and weights_ready
)

run_clicked = st.sidebar.button(
    "开始分割",
    type="primary",
    disabled=not can_segment,
    width="stretch",
)
if uploaded_file is None:
    st.sidebar.caption("先选择图片，按钮才会启用。")
elif image_error is not None:
    st.sidebar.caption("当前文件无法读取，请换一张图片。")
elif image_check is not None and image_check["blockers"]:
    st.sidebar.caption("基础检查未通过，暂不启动分割。")
elif not weights_ready:
    st.sidebar.caption("没有找到项目模型权重文件。")
else:
    st.sidebar.caption("分割调用本机 U-Net，不会使用 API 额度。")

if run_clicked and uploaded_file is not None and image_bytes is not None:
    try:
        st.session_state["segment_error"] = None
        with st.spinner("正在本机运行 U-Net，请稍候…"):
            run_info = run_local_segmentation(
                upload_bytes=image_bytes,
                filename=uploaded_file.name,
                threshold=threshold,
            )
        st.session_state["segment_result"] = {
            **run_info,
            "upload_hash": upload_hash,
            "input_bytes": image_bytes,
            "input_filename": uploaded_file.name,
            "threshold_used": threshold,
        }
    except Exception as error:
        st.session_state["segment_error"] = str(error)

st.sidebar.divider()
st.sidebar.caption(f"当前 Agent 模型：{model_id}")
if using_local_qwen:
    if local_qwen_ready:
        st.sidebar.success("本地 Qwen 服务：运行中")
    else:
        st.sidebar.warning(
            "本地 Qwen 服务未启动。请运行 start_local_qwen.ps1。"
        )
    st.sidebar.caption("本地对话不使用智桥 API 额度。")
else:
    st.sidebar.caption(
        "Agent 对话会使用智桥 API 额度；图片像素不会发送给智桥。"
    )
    st.sidebar.caption(
        "智桥 API Key 状态："
        + ("已配置（隐藏）" if api_key_available else "未配置")
    )
st.sidebar.caption(
    f"本地 U-Net 权重：{'已找到' if weights_ready else '未找到'}"
)

if uploaded_file is None:
    image_status = "未选择"
elif image_error is not None:
    image_status = "无法读取"
else:
    image_status = image_check["status"]

status_a, status_b, status_c = st.columns(3)
status_a.metric("图片检查", image_status)
status_b.metric("分割模式", mode)
status_c.metric("当前阈值", f"{threshold:.2f}")

image_tab, chat_tab, result_tab, comparison_tab, modes_tab, evaluation_tab, log_tab = st.tabs(
    ["图片预览", "Agent 对话", "分割结果", "金标对比", "三模式对比", "模型评价", "运行记录"]
)

with image_tab:
    st.subheader("输入图片")
    if uploaded_file is None:
        st.info("从左侧选择一张图片。上传成功后会在这里预览。")
    elif image_error is not None:
        st.error(f"图片无法读取：{image_error}")
        st.caption("请确认文件没有损坏，并使用 TIFF、PNG 或 JPG 图片。")
    else:
        info_col, preview_col = st.columns([1, 2])
        with info_col:
            if image_check["blockers"]:
                st.error(image_check["status"])
            elif image_check["warnings"]:
                st.warning(image_check["status"])
            else:
                st.success(image_check["status"])

            st.write(f"文件名：{uploaded_file.name}")
            st.write(f"图像格式：{image_format or '未知'}")
            st.write(
                f"像素尺寸：{image_check['width']} × {image_check['height']}"
            )
            st.write(f"宽高比例：{image_check['aspect_ratio']:.2f}")
            st.write(f"原始颜色模式：{image_check['original_mode']}")
            st.write("送入模型时：转换为 RGB")

            for message in image_check["blockers"]:
                st.error(message)
            for message in image_check["warnings"]:
                st.warning(message)
            if not image_check["blockers"] and not image_check["warnings"]:
                st.write("文件、尺寸、比例和颜色的基础检查均通过。")

        with preview_col:
            st.image(image, caption=uploaded_file.name, width="stretch")

        st.info(
            "适用范围提醒：当前模型用 DRIVE 彩色眼底照片训练，输入会缩放到 512×512。"
            "这里的规则不能可靠确认图片里是否真的有眼底，也不能判断疾病。"
        )

with modes_tab:
    st.subheader("同图比较 · 原始 / 快速 / 集成")
    st.caption(f"共用阈值 {threshold:.2f} · 快速使用 B14 种子 123 · 集成使用三个种子的平均概率")
    st.caption("可选上传同尺寸、同方向的血管金标。B14 已用 DRIVE 21–40 号图训练，这些图只适合演示。")
    ready = (can_segment and release is not None and WEIGHTS_PATH.is_file()
             and not manual_label_error and (not manual_label_bytes or manual_label_size == image.size))
    if not release or not WEIGHTS_PATH.is_file():
        st.warning("对比需要原始权重和完整 B14 权重。")
    elif not image:
        st.info("请先在左侧上传眼底图。")
    elif not ready:
        st.warning("请检查图片和金标格式、尺寸。")
    if st.button("运行三模式对比", disabled=not ready, type="primary"):
        st.session_state.pop("mode_results", None)
        try:
            with st.spinner("正在本机运行并计时…"):
                st.session_state["mode_results"] = compare_modes(
                    image_bytes, manual_label_bytes, find_exact_drive_image(image_bytes),
                    release, threshold, session_dir / "compare")
        except Exception as exc:
            st.error(f"对比失败，请检查权重和标注。{exc}")
    if "mode_results" in st.session_state:
        rows, pictures = st.session_state["mode_results"]
        cols = st.columns(4)
        cols[0].image(image, caption="原图", width="stretch")
        for col, title, pic in zip(cols[1:], MODES, pictures):
            col.image(pic, caption=title, width="stretch")
        if manual_label_bytes:
            st.caption("绿为重合，红为误检，蓝为漏检。金标骨架距背景 ≤2 像素归为细中心线，其余归为粗中心线。")
        else:
            st.info("白色表示预测血管。没有金标时只能比较输出和速度，不能判断准确率。")
        st.dataframe(rows, hide_index=True, width="stretch")
        st.caption("耗时为预热后 5 次前向推理中位数，不含读图与加载。上传图与本地 DRIVE 完全匹配时使用视野掩膜。")
        st.info("可在 Agent 对话中输入「解释三模式对比」，对比数据以表格摘要提供，另含文件名等信息，不发送图像像素。")

with chat_tab:
    st.subheader("Agent 对话")
    use_rag = st.radio(
        "选择问答方式", ("图片与工具", "项目知识库（RAG）"), horizontal=True,
        key="chat_mode", label_visibility="collapsed",
    ) == "项目知识库（RAG）"
    if use_rag:
        chat_history_key = "rag_history_" + agent_provider
        st.caption("查询 B0–B15 的实验记录与分割概念。每次只查当前问题，请写明实验编号。"
                   "第一条问题会加载本地检索模型。这里不会读取图片或执行分割。")
        st.info("试着问「B11 单次验证和五折验证的 Dice 分别是多少」或「B14 能报告独立测试 Dice 吗」")
        use_llm = st.checkbox(
            f"用{backend_name}整理资料", value=using_local_qwen and backend_ready,
            disabled=not backend_ready, key="rag_generate_" + agent_provider,
        )
        if not backend_ready:
            st.caption("当前对话后端未就绪，仍可本地检索并核对原文。")
        elif not using_local_qwen:
            st.caption("勾选后，需生成回答时会向智桥发送本次问题和最多三段项目原文，消耗 API 额度。")
    elif using_local_qwen:
        st.caption(
            "文字问题由本地 Qwen 处理；分割仍由本机 U-Net 处理。"
            "本地模式不会把对话发给智桥。"
        )
    else:
        st.caption(
            "文字问题会发送给智桥；触发分割时，本机 U-Net 处理图片，"
            "之后通常还会请求智桥总结。图片像素不会上传，但会使用 API 额度。"
        )

    chat_history = st.session_state.setdefault(chat_history_key, [])
    if st.button("清空对话", key=f"clear_agent_chat_{agent_provider}"):
        st.session_state[chat_history_key] = []
    chat_history = st.session_state[chat_history_key]
    for chat_entry in chat_history:
        render_chat_entry(chat_entry)

    prompt = st.chat_input(
        "输入实验编号或分割概念，例如 B2 怎么做数据增强" if use_rag
        else "问项目问题，或要求分割当前选中的图片",
        max_chars=400 if use_rag else None,
    )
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
                        settings = dict(provider=agent_provider, model=model_id,
                                        api_key=api_key, base_url=base_url)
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
                    answer = f"知识库暂不可用（{type(error).__name__}）。请核对知识库文件和本地检索模型。"
                    st.error(answer)
            elif not backend_ready:
                if using_local_qwen:
                    answer = (
                        "本地 Qwen 服务没有启动。请先在项目目录运行 "
                        "start_local_qwen.ps1，然后再发送问题。"
                    )
                else:
                    answer = (
                        "请先在左侧输入智桥 API Key。输入框会遮挡密钥，"
                        "不要把密钥粘贴到聊天消息里。"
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
                        image_context += " 风险提示：" + "；".join(
                            image_check["warnings"]
                        )
                    if image_check["blockers"]:
                        image_context += " 阻止原因：" + "；".join(
                            image_check["blockers"]
                        )

                def segment_selected_image(tool_threshold):
                    if not can_segment or uploaded_file is None or image_bytes is None:
                        raise RuntimeError(
                            "请先上传一张通过基础检查且存在模型权重的图片。"
                        )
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
                if "mode_results" in st.session_state:
                    image_context += (" 当前三模式对比（原始为历史模型，快速为种子123，集成为三模型概率平均，B14训练过DRIVE 21–40，单图不能证明泛化，"
                                      "无金标不得推断准确率）" + json.dumps(st.session_state["mode_results"][0], ensure_ascii=False))
                try:
                    with st.spinner(f"正在请求{backend_name}…"):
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
                        )
                    answer = turn_result["answer"]
                    assistant_entry["model_used"] = turn_result["model_used"]
                    tool_result = turn_result["tool_result"]
                    if tool_result is not None:
                        st.session_state["segment_result"] = {
                            **tool_result,
                            "upload_hash": upload_hash,
                            "input_bytes": image_bytes,
                            "input_filename": uploaded_file.name,
                            "threshold_used": tool_result["threshold"],
                        }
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
                        st.caption(
                            f"对话模型：{assistant_entry['model_used']}"
                        )
                    if assistant_entry.get("tool_summary"):
                        st.info(assistant_entry["tool_summary"])
                except Exception as error:
                    answer = f"Agent 调用失败：{error}"
                    st.error(answer)

            assistant_entry["content"] = answer
        chat_history.append(assistant_entry)

with result_tab:
    st.subheader("分割结果")
    stored_error = st.session_state.get("segment_error")
    if stored_error:
        st.error(f"本地分割失败：{stored_error}")

    result = st.session_state.get("segment_result")
    if result is None:
        st.info("选择图片后点击左侧“开始分割”，或在 Agent 对话中请求分割。")
    else:
        current_settings_match = (
            upload_hash == result["upload_hash"]
            and abs(threshold - result["threshold_used"]) < 1e-9
        )
        if not current_settings_match:
            st.warning(
                "下面显示的是上一次运行的结果。当前图片或阈值已经变化；"
                "点击“开始分割”可生成与当前设置对应的新结果。"
            )

        input_image = Image.open(BytesIO(result["input_bytes"])).convert("RGB")
        prediction_path = Path(result["prediction_path"])
        probability_path = Path(result["probability_path"])

        if prediction_path.is_file() and probability_path.is_file():
            prediction_image = Image.open(prediction_path).convert("L")
            probability_image = Image.open(probability_path).convert("L")
            red_layer = Image.new("RGB", input_image.size, (255, 0, 0))
            colored_prediction = Image.composite(
                red_layer,
                input_image,
                prediction_image,
            )
            overlay_image = Image.blend(input_image, colored_prediction, 0.45)

            result_a, result_b, result_c = st.columns(3)
            result_a.image(
                overlay_image,
                caption="原图叠加（红色为预测血管）",
                width="stretch",
            )
            result_b.image(
                prediction_image,
                caption="二值分割图（白色为预测血管）",
                width="stretch",
            )
            result_c.image(
                probability_image,
                caption="概率图（越亮表示模型概率越高）",
                width="stretch",
            )

            metric_a, metric_b, metric_c = st.columns(3)
            metric_a.metric("推理设备", result["device"])
            metric_b.metric(
                "运行耗时（含模型载入）",
                f"{result['elapsed_seconds']:.2f} 秒",
            )
            metric_c.metric(
                "预测血管像素比例",
                f"{result['predicted_vessel_pixel_percent']:.2f}%",
            )
            st.caption(
                f"本次阈值：{result['threshold_used']:.2f}。"
                "预测血管像素比例不是准确率；没有人工标注时不能据此算 Dice。"
            )
            if result["fov_mask_applied"]:
                st.caption("已找到这张 DRIVE 原图对应的视野遮罩，并在视野外屏蔽预测。")
            else:
                st.caption(
                    "没有与上传图像匹配的 DRIVE 视野遮罩；预测结果未做视野外屏蔽。"
                )
        else:
            st.error("结果图片文件未找到。请重新点击“开始分割”运行。")

with comparison_tab:
    st.subheader("人工金标对比")
    st.caption(
        "上传和当前分割图片对应的人工血管标注。程序要求原图、预测和金标尺寸完全一致，"
        "不会自动拉伸或裁剪金标。仅尺寸一致仍不能证明金标属于同一张照片，请确认来源和方向。"
    )

    segmentation_result = st.session_state.get("segment_result")
    if manual_label_error:
        st.error(f"人工标注无法读取：{manual_label_error}")
    elif segmentation_result is None:
        st.info("先上传图片并运行一次本地 U-Net 分割，再上传对应的人工金标。")
    elif upload_hash != segmentation_result.get("upload_hash"):
        st.warning("当前上传图片与最近一次分割的图片不同；请先对当前图片重新分割。")
    elif manual_label_file is None:
        st.info("请在左侧上传黑底白线的人工血管标注（PNG、TIFF 或 GIF）。")
    else:
        with Image.open(BytesIO(segmentation_result["input_bytes"])) as opened_source:
            segmentation_size = opened_source.size
        if manual_label_size != segmentation_size:
            st.error(
                f"尺寸不匹配：原图/预测为 {segmentation_size[0]}×{segmentation_size[1]}，"
                f"金标为 {manual_label_size[0]}×{manual_label_size[1]}。"
                "请提供同尺寸、同方向、同裁剪范围的标注。"
            )
        elif not Path(segmentation_result["prediction_path"]).is_file():
            st.error("预测分割图文件不存在，请重新运行分割。")
        else:
            st.success(
                f"尺寸匹配：{segmentation_size[0]}×{segmentation_size[1]}。"
                "请确认金标确实来自这张照片且没有翻转。"
            )
            if st.button(
                "计算 Dice 并生成差异图",
                key="run_manual_comparison",
            ):
                try:
                    comparison = compare_prediction_to_manual(
                        input_image_bytes=segmentation_result["input_bytes"],
                        prediction_path=segmentation_result["prediction_path"],
                        manual_label_bytes=manual_label_bytes,
                        fov_mask_path=(
                            segmentation_result.get("fov_mask_path")
                            if segmentation_result.get("fov_mask_applied")
                            else None
                        ),
                    )
                    comparison.update(
                        {
                            "input_hash": segmentation_result["upload_hash"],
                            "manual_label_hash": manual_label_hash,
                            "prediction_hash": sha256(
                                Path(segmentation_result["prediction_path"]).read_bytes()
                            ).hexdigest(),
                            "input_filename": segmentation_result["input_filename"],
                            "manual_label_filename": manual_label_file.name,
                            "threshold_used": segmentation_result["threshold_used"],
                        }
                    )
                    comparison.update(
                        persist_comparison_result(
                            comparison,
                            segmentation_result,
                            manual_label_file.name,
                        )
                    )
                    st.session_state["manual_comparison_result"] = comparison
                    st.session_state["manual_comparison_error"] = None
                except Exception as error:
                    st.session_state["manual_comparison_error"] = str(error)

    comparison_error = st.session_state.get("manual_comparison_error")
    if comparison_error:
        st.error(f"金标对比失败：{comparison_error}")

    comparison = st.session_state.get("manual_comparison_result")
    comparison_context = make_comparison_context(
        comparison,
        segmentation_result,
        upload_hash,
        manual_label_hash,
    )
    if comparison is not None and comparison_context.startswith("图像："):
        st.markdown("#### 定量结果")
        metric_a, metric_b, metric_c, metric_d = st.columns(4)
        metric_a.metric("Dice", f"{comparison['dice']:.4f}")
        metric_b.metric("IoU", f"{comparison['iou']:.4f}")
        metric_c.metric("敏感度", f"{comparison['sensitivity']:.4f}")
        metric_d.metric("精确率", f"{comparison['precision']:.4f}")

        count_a, count_b, count_c, count_d = st.columns(4)
        count_a.metric("TP 正确血管", f"{comparison['tp']:,}")
        count_b.metric("FP 误检", f"{comparison['fp']:,}")
        count_c.metric("FN 漏检", f"{comparison['fn']:,}")
        count_d.metric("TN 正确背景", f"{comparison['tn']:,}")
        st.caption(
            f"Dice = 2TP / (2TP + FP + FN)。本次阈值 "
            f"{comparison['threshold_used']:.2f}；"
            f"预测血管占有效视野 {comparison['predicted_vessel_percent']:.2f}%，"
            f"金标血管占有效视野 {comparison['manual_vessel_percent']:.2f}%。"
        )
        if comparison["fov_mask_applied"]:
            st.caption(
                "计算已限定在 DRIVE FOV 视野内；"
                f"视野外被忽略的金标血管像素："
                f"{comparison['ignored_manual_vessel_pixels_outside_fov']}。"
            )
        else:
            st.caption("没有匹配的 FOV 遮罩，本次指标按整张图计算。")

        st.markdown("#### 同屏查看")
        st.caption(
            "叠加图：绿色为预测与金标重合；红色为误检（FP）；"
            "蓝色为漏检（FN）。AI 预测和金标二值图也并排显示。"
        )
        image_columns = st.columns(4)
        with Image.open(BytesIO(segmentation_result["input_bytes"])) as opened_input:
            comparison_input = opened_input.convert("RGB")
        with Image.open(BytesIO(comparison["prediction_mask_png"])) as opened_prediction:
            comparison_prediction = opened_prediction.copy()
        with Image.open(BytesIO(comparison["manual_mask_png"])) as opened_manual:
            comparison_manual = opened_manual.copy()
        with Image.open(BytesIO(comparison["error_overlay_png"])) as opened_overlay:
            comparison_overlay = opened_overlay.copy()

        image_columns[0].image(
            comparison_input,
            caption="原图",
            width="stretch",
        )
        image_columns[1].image(
            comparison_prediction,
            caption="AI 预测（二值）",
            width="stretch",
        )
        image_columns[2].image(
            comparison_manual,
            caption="人工金标（二值）",
            width="stretch",
        )
        image_columns[3].image(
            comparison_overlay,
            caption="差异叠加",
            width="stretch",
        )
        st.caption(
            f"本地报告：{comparison['report_path']}。"
            "Agent 只会读取上面的数值统计，不会收到这些图像像素。"
        )

        if backend_ready:
            if st.button(
                (
                    "让 Agent 解释这组差异（本地 Qwen）"
                    if using_local_qwen
                    else "让 Agent 解释这组差异（会使用智桥 API 额度）"
                ),
                key=f"explain_manual_comparison_{agent_provider}",
            ):
                question = (
                    "请根据本次人工金标对比数据，先判断误检和漏检哪一种更突出，"
                    "再解释可能原因，并给我一个下一步检查建议。"
                    "请区分数据能证明的事实和推测，不要声称看到了叠加图。"
                )
                chat_history = st.session_state.setdefault(chat_history_key, [])
                try:
                    with st.spinner(f"正在请求{backend_name}分析差异…"):
                        explanation = run_chat_turn(
                            history=list(chat_history),
                            user_message=question,
                            provider=agent_provider,
                            model=model_id,
                            api_key=api_key,
                            base_url=base_url,
                            image_context=(
                                f"{segmentation_result['input_filename']}，"
                                f"{comparison['width']}×{comparison['height']}，"
                                "本地基础输入检查已通过。"
                            ),
                            comparison_context=comparison_context,
                            default_threshold=threshold,
                            segment_callback=None,
                            allow_tools=False,
                        )
                    chat_history.append({"role": "user", "content": question})
                    answer = explanation["answer"]
                    chat_history.append(
                        {
                            "role": "assistant",
                            "content": answer,
                            "model_used": explanation["model_used"],
                        }
                    )
                    st.markdown(answer)
                    st.caption(
                        f"对话模型：{explanation['model_used']}；"
                        "这段解释也已加入当前后端的 Agent 对话记录。"
                    )
                except Exception as error:
                    st.error(f"Agent 分析失败：{error}")
        else:
            if using_local_qwen:
                st.info("启动本地 Qwen 后，可以让它解释这组差异。")
            else:
                st.info("在左侧配置智桥 API Key 后，可以让 Agent 解释这些差异。")
    elif comparison is not None:
        st.warning(
            "已有对比结果，但当前图像、金标或预测已变化。请为当前图片重新分割，"
            "再重新计算金标对比。"
        )
with evaluation_tab:
    st.subheader("原始模型评价（固定历史权重）")
    st.caption("本页独立于侧栏分割模式。请在三模式对比页查看 B14 结果。")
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
        for column, (label, metric) in zip(st.columns(4), [
            ("Dice", "macro_dice"), ("IoU", "macro_iou"),
            ("灵敏度", "macro_sensitivity"), ("精确率", "macro_precision")
        ]):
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
        for column, example in zip(
            error_columns, evaluation_report["error_examples"]
        ):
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
with log_tab:
    st.subheader("运行记录")
    result = st.session_state.get("segment_result")
    if result is None:
        st.info("还没有分割记录。")
    else:
        st.write(f"输入图片：{result['input_filename']}")
        st.write(f"阈值：{result['threshold_used']:.2f}")
        st.write(f"运行设备：{result['device']}")
        st.write(f"耗时：{result['elapsed_seconds']:.2f} 秒")
        st.write(f"预测血管像素比例：{result['predicted_vessel_pixel_percent']:.2f}%")
        st.write(f"分割图：{result['prediction_path']}")
        st.write(f"概率图：{result['probability_path']}")















