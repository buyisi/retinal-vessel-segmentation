"""Small HTTP client for the user's ZhiBridge OpenAI-compatible API."""

import os

import requests


DEFAULT_BASE_URL = "https://zhiqiao.ai/v1"
DEFAULT_MODEL = "deepseek-v4.1-flash"
DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:8081/v1"
DEFAULT_LOCAL_MODEL = "Qwen3-1.7B-Q4_K_M.gguf"


def get_api_settings(model=None, api_key=None, base_url=None, provider="zhiqiao"):
    """Resolve settings for either the hosted API or local Qwen server."""
    if provider == "local":
        selected_base_url = (
            base_url or os.getenv("LOCAL_LLM_BASE_URL") or DEFAULT_LOCAL_BASE_URL
        ).rstrip("/")
        selected_model = (
            model or os.getenv("LOCAL_LLM_MODEL") or DEFAULT_LOCAL_MODEL
        )
        # Local llama.cpp does not require a key. Do not forward a hosted API key.
        return None, selected_base_url, selected_model

    if provider != "zhiqiao":
        raise ValueError(f"未知模型后端：{provider}")

    selected_key = api_key or os.getenv("ZHIQIAO_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not selected_key:
        raise RuntimeError(
            "没有找到智桥 API key。请在界面侧栏输入，或在 PowerShell 设置 ZHIQIAO_API_KEY。"
        )

    selected_base_url = (
        base_url or os.getenv("ZHIQIAO_BASE_URL") or DEFAULT_BASE_URL
    ).rstrip("/")
    selected_model = (
        model
        or os.getenv("ZHIQIAO_MODEL")
        or os.getenv("OPENAI_MODEL")
        or DEFAULT_MODEL
    )
    return selected_key, selected_base_url, selected_model


def chat_completion(
    messages,
    tools=None,
    model=None,
    api_key=None,
    base_url=None,
    provider="zhiqiao",
    temperature=None,
    max_tokens=None,
):
    """Call one chat-completions request through ZhiBridge or local Qwen."""
    selected_key, selected_base_url, selected_model = get_api_settings(
        model=model,
        api_key=api_key,
        base_url=base_url,
        provider=provider,
    )
    backend_name = "本地 Qwen" if provider == "local" else "智桥 API"
    request_body = {
        "model": selected_model,
        "messages": messages,
        "stream": False,
    }
    if temperature is not None:
        request_body["temperature"] = temperature
    if max_tokens is not None:
        request_body["max_tokens"] = max_tokens
    if tools:
        request_body["tools"] = tools
        request_body["tool_choice"] = "auto"

    headers = {"Content-Type": "application/json"}
    if selected_key:
        headers["Authorization"] = f"Bearer {selected_key}"

    try:
        response = requests.post(
            selected_base_url + "/chat/completions",
            headers=headers,
            json=request_body,
            timeout=120,
        )
    except requests.RequestException as error:
        raise RuntimeError(
            f"无法连接{backend_name}：{error}。"
            + (
                "请先启动 start_local_qwen.ps1，并确认本地服务端口为 8081。"
                if provider == "local"
                else "请确认 Base URL 和网络连接。"
            )
        ) from error

    if not response.ok:
        details = response.text[:1200]
        raise RuntimeError(
            f"{backend_name} 返回 HTTP {response.status_code}。"
            + (
                f"请检查本地模型服务。服务信息：{details}"
                if provider == "local"
                else f"请核对密钥、模型 ID 和账户额度。服务信息：{details}"
            )
        )

    try:
        data = response.json()
    except ValueError as error:
        raise RuntimeError(f"{backend_name} 返回的内容不是有效 JSON。") from error

    if not isinstance(data, dict) or "choices" not in data:
        raise RuntimeError(
            f"{backend_name} 返回格式中没有 choices。请检查 Base URL 是否以 /v1 结尾。"
        )
    return data
