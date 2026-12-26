"""Optional integration check using real Streamlit interactions. Never calls the hosted backend."""

from streamlit.testing.v1 import AppTest

from rag import ROOT


def run():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not app.exception, app.exception
    app.button(key="read_notes").click().run()
    app.radio(key="agent_backend_selection").set_value("本地 Qwen")
    app.radio(key="chat_mode").set_value("项目知识库（RAG）")
    app.run()
    assert not app.exception, app.exception
    key = "rag_history_local"

    def ask(question, *expected):
        app.chat_input[0].set_value(question).run()
        assert not app.exception, app.exception
        last = app.session_state[key][-1]
        print(question, last.get("route"), last["content"][:160], flush=True)
        assert all(x in last["content"] for x in expected), last["content"]
        assert last["sources"] and len(app.expander) > 0
        return last

    ask("B11 单次验证和五折验证的 Dice 分别是多少", "0.73713", "0.76084")
    ask("B14 独立测试 Dice 是多少", "金标", "无法")
    result = ask("B2 数据增强时金标插值方法", "最近邻")
    assert result["route"] == "模型回答", "请先启动本地千问"
    app.checkbox(key="rag_generate_local").uncheck().run()
    ask("B14 测试图共生成多少张掩膜", "80")
    assert len(app.session_state[key]) == 8
    app.radio(key="chat_mode").set_value("图片与工具").run()
    assert not app.exception and len(app.chat_message) == 0
    app.radio(key="chat_mode").set_value("项目知识库（RAG）").run()
    assert len(app.chat_message) == 8
    app.button(key="clear_agent_chat_local").click().run()
    assert not app.session_state[key] and not app.exception
    print("Streamlit smoke test passed")


if __name__ == "__main__":
    run()
