"""Chat UI with a strict boundary between upload data and the project archive."""

import streamlit as st
from agent import ask
from agent_tools import compare
from version_library import versions


def render(message):
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.text(message["content"])
            return
        st.markdown(message["content"])
        st.caption(message["route"])
        if message.get("sources"):
            with st.expander("核对来源与原文"):
                for i, item in enumerate(message["sources"], 1):
                    st.markdown(f"**[{i}] {item['title']}**")
                    st.caption(item["source"])
                    st.text(item["text"])


def learning_page():
    st.subheader("学习助手")
    st.caption("只查实验记录和项目文档。助手看不到上传内容，不能执行操作。每次请写明实验编号。")
    mode = st.radio(
        "文档选段方式", ["本地检索", "本地 Qwen", "智桥 API"], horizontal=True, key="study_backend"
    )
    provider = {"本地检索": None, "本地 Qwen": "local", "智桥 API": "zhiqiao"}[mode]
    key = None
    if provider == "zhiqiao":
        key = st.text_input("智桥 API Key", type="password", key="study_secret") or None
        st.caption(
            "输入密钥后，概念问题可能发送本次问题和最多三段项目资料并消耗额度。留空时仅本地检索。版本数据在本机查表。"
        )
    elif provider:
        st.caption("千问只挑选资料编号。最终内容采用原文与本地表格。")
    history = st.session_state.setdefault("study_history", [])
    selected = st.session_state.pop("pending_pairs", None)
    prompt = None
    with st.container(horizontal=True):
        for i, question in enumerate(
            [
                "比较 B10 三个种子的 Dice",
                "B13 集成和种子 123 的细粗血管召回如何",
                "B14 有独立测试成绩吗",
                "B10 种子 42 的阈值 0.35 和 0.40 有什么差异",
            ]
        ):
            if st.button(question, key=f"study_prompt_{i}"):
                prompt = question
    if history and st.button("清空问答", key="clear_study"):
        history.clear()
    for msg in history:
        render(msg)
    text = st.chat_input("询问版本、种子、阈值或评价概念", max_chars=400)
    prompt = text or prompt
    if selected:
        prompt = "总结已选记录　" + "、".join(f"{uid}（{key}）" for uid, key in selected)
    if prompt:
        user = {"role": "user", "content": prompt}
        render(user)
        try:
            with st.spinner("核对已归档的证据…"):
                if selected:
                    answer = compare([(versions()[uid], t) for uid, t in selected])
                    answer["route"] = "本地只读对比"
                else:
                    answer = ask(prompt, provider=provider, api_key=key)
        except (OSError, RuntimeError, ValueError, KeyError, ImportError):
            st.warning("资料暂时无法核对。请检查本地知识快照和检索依赖。")
            return
        response = dict(role="assistant", **answer)
        render(response)
        history.extend([user, response])
        del history[:-24]
