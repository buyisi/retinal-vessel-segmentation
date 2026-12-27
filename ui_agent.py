"""Shared, read-only experiment Q&A. History is session-local, never sent to a model."""

import streamlit as st
from lesson_agent import explain, BACKENDS, LOCAL
from course import MISSING


def remember_backend():
    st.session_state.chosen_backend = st.session_state.backend_widget


def answer_block(answer):
    st.caption(answer["route"])
    if answer["refused"]:
        st.warning(answer["facts"][0])
        return
    if answer.get("focus"):
        st.success("模型选读　" + answer["focus"])
    for title, k in [("实验事实", "facts"), ("可能原因", "hypotheses"), ("仍需验证", "limits")]:
        st.markdown("**" + title + "**")
        for line in answer[k] or ["没有足够依据提出具体原因。"]:
            st.markdown("- " + line)
    st.info("相关概念　" + answer["concept"])
    with st.expander("核对证据与出处"):
        for doc in answer["sources"]:
            st.markdown("**" + doc["title"] + "**")
            st.text(doc["text"])
            st.caption(doc["source"])


def ask_panel(pairs, region):
    state = st.session_state
    state.setdefault("backend_widget", state.get("chosen_backend", next(iter(BACKENDS))))
    state.setdefault("study_history", [])
    pid = (tuple(pairs), region)
    with st.container(key="qa"):
        st.markdown("**向学习助手提问**")
        st.caption("本次范围　" + " ／ ".join(f"{u} · {k}" for u, k in pairs) + "　" + region)
        backend = st.selectbox(
            "对话后端", list(BACKENDS), key="backend_widget", on_change=remember_backend
        )
        key = None
        if backend != LOCAL:
            st.caption(
                "云端模式 · 仅在提交问题时发送归纳后的学习目标、所选参数与统计、实验说明和知识摘录。不会发送原图、原始问题、代码、路径或历史。可能使用 API 额度。"
            )
            key = st.text_input(
                backend + " 密钥",
                type="password",
                placeholder="未填时只展示本机证据，不调用其他模型",
                key="credential_" + backend,
            )
        else:
            st.caption("本地模式 · 使用本机 8081 端口的千问。不会请求云端，也不会自动启动服务。")
        questions = (
            ["阈值提高会怎样？", "为什么细血管容易漏检？", "随机种子为什么影响结果？"]
            if len(pairs) == 1
            else ["这些差异可能来自什么？", "哪组细血管保留得更多？", "怎样答辩这组对比？"]
        )
        prompt = None
        with st.container(horizontal=True):
            for i, q in enumerate(questions):
                if st.button(q, key=f"example_q{i}"):
                    prompt = q
        with st.form("question_" + str(pid), clear_on_submit=True):
            typed = st.text_input(
                "针对当前实验提问",
                placeholder="例如，Dice 较高就说明所有血管都分好了吗？",
                max_chars=400,
                key="lesson_question",
            )
            if st.form_submit_button("查证并解释", type="primary"):
                prompt = typed.strip()
        if prompt:
            try:
                with st.spinner("正在核对参数、指标和项目资料…"):
                    answer = explain(prompt, pairs, region, backend, key)
                state.study_history.insert(
                    0, dict(pid=pid, answer=answer, question=prompt, backend=backend)
                )
                del state.study_history[25:]
            except (RuntimeError, ValueError, ImportError, OSError, KeyError):
                st.warning(MISSING + "。未能完成本地检索，未切换到其他模型。")
                return
        history = [q for q in state.study_history if q["pid"] == pid and q["backend"] == backend]
        if history:
            st.text(history[0]["question"])
            answer_block(history[0]["answer"])
            return history[0]["answer"]
