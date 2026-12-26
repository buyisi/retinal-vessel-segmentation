"""Learning Agent: ZhiBridge DeepSeek chooses when to run the local U-Net."""

import argparse
import json
import os
from pathlib import Path

from agent_tools import SEGMENT_IMAGE_TOOL, execute_tool, resolve_drive_image_path
from llm_client import DEFAULT_MODEL, chat_completion


MAX_TOOL_CALLS = 1

AGENT_INSTRUCTIONS = """
你是一个眼底血管分割项目的中文学习助手。
用户指定的 DRIVE 图像由本地程序处理。用户要求分割或预测时，调用
segment_image 工具。不要把分割预测说成医学诊断。根据工具结果解释阈值、
血管像素比例和输出文件。如果工具返回错误，说明错误，不要编造结果。
""".strip()


def make_tools():
    """Use the standard chat-completions function-tool format."""
    return [
        {
            "type": "function",
            "function": SEGMENT_IMAGE_TOOL,
        }
    ]


def summarize_for_model(result):
    """Send result metrics to ZhiBridge without exposing full local paths."""
    return {
        "prediction_file": Path(result["prediction_path"]).name,
        "probability_file": Path(result["probability_path"]).name,
        "threshold": result["threshold"],
        "predicted_vessel_pixel_percent": result[
            "predicted_vessel_pixel_percent"
        ],
        "device": result["device"],
        "fov_mask_applied": result["fov_mask_applied"],
    }


def run_agent(image_path, message, model=None):
    """Ask the hosted model, run its requested local tool, and return its answer."""
    selected_image = resolve_drive_image_path(image_path)
    messages = [
        {"role": "system", "content": AGENT_INSTRUCTIONS},
        {"role": "user", "content": message},
    ]
    tools = make_tools()
    local_result = None
    response_model = model or os.getenv("ZHIQIAO_MODEL") or DEFAULT_MODEL
    calls_executed = 0

    for _ in range(MAX_TOOL_CALLS + 2):
        data = chat_completion(messages=messages, tools=tools, model=model)
        if data.get("model"):
            response_model = data["model"]

        choices = data.get("choices", [])
        if not choices:
            raise RuntimeError("智桥 API 没有返回 choices。")

        assistant_message = choices[0].get("message", {})
        tool_calls = assistant_message.get("tool_calls") or []
        if not tool_calls:
            return {
                "answer": assistant_message.get("content") or "模型没有返回文字。",
                "tool_result": local_result,
                "model_used": response_model,
            }

        if calls_executed + len(tool_calls) > MAX_TOOL_CALLS:
            return {
                "answer": (
                    "模型再次请求调用分割工具，但本次最多执行一次。"
                    "请查看 outputs 文件夹中的第一次结果。"
                ),
                "tool_result": local_result,
                "model_used": response_model,
            }

        messages.append(assistant_message)
        for tool_call in tool_calls:
            function = tool_call.get("function", {})
            try:
                arguments = json.loads(function.get("arguments") or "{}")
                local_result = execute_tool(
                    tool_name=function.get("name", ""),
                    arguments=arguments,
                    image_path=selected_image,
                )
                tool_output = {
                    "ok": True,
                    "result": summarize_for_model(local_result),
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
            calls_executed += 1

    return {
        "answer": "Agent 已达到本次交互的调用上限。",
        "tool_result": local_result,
        "model_used": response_model,
    }


def main():
    parser = argparse.ArgumentParser(
        description="通过智桥 DeepSeek API 调用本地 U-Net 分割 DRIVE 眼底图片。"
    )
    parser.add_argument(
        "image",
        type=Path,
        help="项目中的 DRIVE TIFF 图片，例如 data/DRIVE/test/images/01_test.tif",
    )
    parser.add_argument(
        "--message",
        default="请对我选中的这张 DRIVE 眼底图像进行血管分割，并解释输出。",
        help="你想让 Agent 做什么；默认请求血管分割。",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("ZHIQIAO_MODEL", DEFAULT_MODEL),
        help=f"智桥模型 ID，默认：{DEFAULT_MODEL}",
    )
    args = parser.parse_args()

    try:
        result = run_agent(args.image, args.message, args.model)
    except Exception as error:
        parser.exit(status=1, message=f"Agent 未运行：{error}\n")

    print(f"API 模型：{result['model_used']}")
    print("Agent 回答：")
    print(result["answer"])
    if result["tool_result"] is not None:
        print("\n本地分割文件：")
        print(f"二值分割图：{result['tool_result']['prediction_path']}")
        print(f"概率图：{result['tool_result']['probability_path']}")
        print(f"运行设备：{result['tool_result']['device']}")


if __name__ == "__main__":
    main()
