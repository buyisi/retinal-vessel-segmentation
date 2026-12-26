"""Chat turn controller for the local Streamlit Agent UI."""

from drive_protocol import THRESHOLD
from copy import deepcopy
import json

from agent_tools import SEGMENT_IMAGE_TOOL
from llm_client import (
    DEFAULT_LOCAL_MODEL,
    DEFAULT_MODEL,
    chat_completion,
)

MAX_TOOL_CALLS = 1


def make_ui_tools(default_threshold):
    """Create the local segmentation tool advertised to the selected model."""
    definition = deepcopy(SEGMENT_IMAGE_TOOL)
    definition["description"] = (
        "Run the user's selected retinal image through the local U-Net. "
        "The image file stays on the user's computer. Use only when the user "
        "explicitly asks to segment/predict the currently selected image."
    )
    definition["parameters"]["properties"]["threshold"]["description"] = (
        f"Probability threshold between 0 and 1. If the user did not specify "
        f"one, use the current UI value {default_threshold:.2f}."
    )
    definition["parameters"]["required"] = []
    return [{"type": "function", "function": definition}]


def summarize_tool_result(result):
    """Return only compact, non-sensitive facts to the selected language model."""
    return {
        "prediction_file": result["prediction_path"].split("\\")[-1].split("/")[-1],
        "probability_file": result["probability_path"].split("\\")[-1].split("/")[-1],
        "threshold": result["threshold"],
        "predicted_vessel_pixel_percent": result["predicted_vessel_pixel_percent"],
        "device": result["device"],
        "elapsed_seconds": round(result.get("elapsed_seconds", 0.0), 2),
        "fov_mask_applied": result["fov_mask_applied"],
    }


def run_chat_turn(
    history,
    user_message,
    *,
    provider="zhiqiao",
    model=None,
    api_key=None,
    base_url=None,
    image_context="当前没有图片信息。",
    default_threshold=THRESHOLD,
    segment_callback=None,
    comparison_context="当前没有与这张图匹配的人工金标对比结果。",
    allow_tools=True,
):
    """Call the selected model, execute at most one local tool, and reply."""
    selected_model = model or (DEFAULT_LOCAL_MODEL if provider == "local" else DEFAULT_MODEL)
    backend_name = "本地 Qwen" if provider == "local" else "智桥 API"
    system_prompt = f"""
你是一个眼底血管分割学习项目的中文助手。
你可以回答 Python、U-Net、图像分割、Dice、模型评估和项目结构等问题。
如果用户明确要求分割或预测当前选中的图片，调用 segment_image 工具。
用户没指定阈值时，使用界面当前阈值 {default_threshold:.2f}。
当前图片信息：{image_context}
当前人工金标比较数据：{comparison_context}
你只能看到上面的文字信息，不能看到图片像素；不要声称自己看到了图片，
也不要仅凭文件名断定图片一定是眼底照片。
若有人工金标差异数据，要结合 TP、FP、FN、Dice、敏感度和精确率解释偏差。
FP 指真实背景被预测成血管，红色误检。FN 指真实血管被预测为背景，蓝色漏检。必须先比较两者的实际数量。
把这些原因说成待核查假设，不要把统计量当成看过差异图。
工具输出的血管像素比例不是准确率；没有人工标注时不能给出 Dice。
结果仅用于算法学习，不是医学诊断。
""".strip()

    messages = [{"role": "system", "content": system_prompt}]
    messages.extend(
        {
            "role": message["role"],
            "content": message["content"],
        }
        for message in history
        if message.get("role") in {"user", "assistant"}
    )
    messages.append({"role": "user", "content": user_message})

    tools = make_ui_tools(default_threshold) if allow_tools else []
    data = chat_completion(
        messages=messages,
        tools=tools,
        model=selected_model,
        api_key=api_key,
        base_url=base_url,
        provider=provider,
    )
    model_used = selected_model if provider == "local" else data.get("model") or selected_model
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"{backend_name} 没有返回 choices。")

    assistant_message = choices[0].get("message") or {}
    tool_calls = assistant_message.get("tool_calls") or []
    local_result = None
    if not tool_calls:
        return {
            "answer": assistant_message.get("content") or "模型没有返回文字。",
            "tool_result": None,
            "model_used": model_used,
        }

    # Keep only standard conversation fields. Local Qwen may also return a
    # reasoning_content field; it is not needed in the follow-up request or UI.
    assistant_turn = {"role": "assistant", "tool_calls": tool_calls}
    if assistant_message.get("content") is not None:
        assistant_turn["content"] = assistant_message["content"]
    messages.append(assistant_turn)
    for index, tool_call in enumerate(tool_calls):
        function = tool_call.get("function") or {}
        try:
            if index >= MAX_TOOL_CALLS:
                raise RuntimeError("本次对话最多执行一次本地分割。")
            if function.get("name") != SEGMENT_IMAGE_TOOL["name"]:
                raise ValueError(f"未知工具：{function.get('name', '')}")

            arguments = json.loads(function.get("arguments") or "{}")
            if not isinstance(arguments, dict):
                raise TypeError("工具参数必须是 JSON 对象。")
            threshold = arguments.get("threshold", default_threshold)
            if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
                raise TypeError("分割阈值必须是数字。")
            threshold = float(threshold)
            if not 0.0 < threshold < 1.0:
                raise ValueError("分割阈值必须大于 0 且小于 1。")
            if segment_callback is None:
                raise RuntimeError("当前没有可用于分割的图片。")

            local_result = segment_callback(threshold)
            tool_output = {
                "ok": True,
                "result": summarize_tool_result(local_result),
            }
        except Exception as error:
            tool_output = {"ok": False, "error": str(error)}

        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.get("id", ""),
                "content": json.dumps(tool_output, ensure_ascii=False),
            }
        )

    # Ask once for a user-facing explanation. No tools are offered on this turn.
    try:
        follow_up = chat_completion(
            messages=messages,
            tools=[],
            model=selected_model,
            api_key=api_key,
            base_url=base_url,
            provider=provider,
        )
        follow_choices = follow_up.get("choices") or []
        if not follow_choices:
            answer = f"本地工具已返回结果，但{backend_name}没有返回最终说明。"
        else:
            follow_message = follow_choices[0].get("message") or {}
            answer = follow_message.get("content") or ("本地工具已执行；模型没有生成文字说明。")
            if follow_message.get("tool_calls"):
                answer = "本次工具调用已达到上限，请查看本机分割结果页。"
        model_used = selected_model if provider == "local" else follow_up.get("model") or model_used
    except Exception as error:
        answer = (
            f"本地分割已执行，但请求{backend_name}生成文字总结失败："
            f"{error}。请直接查看“分割结果”页。"
        )

    return {
        "answer": answer,
        "tool_result": local_result,
        "model_used": model_used,
    }


def guided_comparison(comparison, context, **settings):
    """Use measured counts for facts. The model may choose one reviewed teaching tip."""
    fp, fn = comparison["fp"], comparison["fn"]
    if fp > fn:
        summary = f"误检比漏检多 {fp-fn:,} 个像素。"
        focus = "先放大红色区域，看它们是否集中在血管边缘或视野边界。"
        threshold_tip = "在同一张图上稍微调高阈值，再看误检是否减少、漏检是否增加。"
        hypothesis = "背景纹理、边缘响应或较低的判定阈值都可能让模型多画血管。"
    elif fn > fp:
        summary = f"漏检比误检多 {fn-fp:,} 个像素。"
        focus = "先放大蓝色区域，看细分支是否连续、低对比度位置是否容易漏掉。"
        threshold_tip = "在同一张图上稍微调低阈值，再看漏检是否减少、误检是否增加。"
        hypothesis = "缩放、局部对比度偏低或较高的判定阈值都可能让细血管被漏掉。"
    else:
        summary = "两类错误的像素数相同。"
        focus = "放大差异图，对照人工标注和预测的边缘位置。"
        threshold_tip = "保持同一个阈值，换一张有对应标注的图复核。"
        hypothesis = (
            "像素数量相同无法说明两张掩膜的空间位置相同。" if fp else "本次统计区域内两张二值掩膜相同。"
        )

    facts = (
        f"**{summary}** 本次 Dice 为 {comparison['dice']:.4f}，阈值为 {comparison['threshold_used']:.2f}。\n\n"
        f"- 红色误检（FP）共 **{fp:,}** 个像素。金标是背景，模型画成了血管。\n"
        f"- 蓝色漏检（FN）共 **{fn:,}** 个像素。金标是血管，模型判成了背景。\n\n"
        f"精确率为 {comparison['precision']:.2%}，灵敏度为 {comparison['sensitivity']:.2%}。"
    )
    tips = {
        "1": focus,
        "2": threshold_tip,
        "3": "核对标注是否与原图同源，检查裁剪、方向和位置是否一致。",
    }
    selected = "1"
    source = "本地统计与检查建议"
    if fp or fn:
        try:
            choice = run_chat_turn(
                history=[],
                user_message="根据当前金标差异选一个最合适的检查建议。只输出对应的数字 1、2 或 3。"
                + json.dumps(tips, ensure_ascii=False),
                comparison_context=context,
                segment_callback=None,
                allow_tools=False,
                **settings,
            )
            code = choice["answer"].strip().strip("。.")
            if code in tips:
                selected = code
                source = f"{choice['model_used']} 选择建议 · 指标由本机计算"
        except (RuntimeError, ValueError, KeyError, TypeError, IndexError):
            source = "本地统计与检查建议（对话服务暂不可用）"
    caveat = "仅凭统计无法确定原因。" if fp or fn else "单图结果不能代表独立测试表现。"
    return {
        "answer": f"{facts}\n\n{hypothesis}{caveat}\n\n**建议下一步**　{tips[selected]}",
        "model_used": source,
        "tool_result": None,
    }
