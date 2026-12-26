"""Exercise B17 with local DRIVE files. No cloud, no API key, no new training."""

from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent


def run():
    images = ROOT / "data/DRIVE/training/images"
    image = images / "21_training.tif"
    gold = images.parent / "1st_manual/21_manual1.gif"
    if not image.is_file() or not gold.is_file():
        raise FileNotFoundError("请先准备 DRIVE 21 号训练原图与标注。")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=150).run()
    state = app.session_state

    def check(stage=None):
        assert not app.exception, app.exception
        if stage is not None:
            assert state["stage"] == stage, (stage, state["stage"])
        assert not app.error, [item.value for item in app.error]

    def click(key, stage=None):
        app.button(key=key).click().run()
        check(stage)

    def workspace(page):
        app.segmented_control(key="workspace").set_value(page).run()
        check()

    check(0)
    app.file_uploader(key="image_upload").upload("bad.png", b"bad", "image/png").run()
    assert app.error and "segment_result" not in state
    app.button[0].click().run()
    check(0)
    app.file_uploader(key="image_upload").upload(image.name, image.read_bytes(), "image/tiff").run()
    check(1)
    workspace("模型评价")
    assert app.button(key="run_multimetric_evaluation")
    workspace("图像分割")
    check(1)
    click("run_segmentation", 2)
    first_file = Path(state["segment_result"]["prediction_path"])
    assert first_file.is_file() and len(app.download_button) == 3
    click("to_gold", 3)
    wrong = BytesIO()
    Image.new("L", (64, 64)).save(wrong, format="PNG")
    app.file_uploader(key="gold_upload").upload("wrong.png", wrong.getvalue(), "image/png").run()
    assert app.error and "尺寸不匹配" in app.error[0].value
    assert "manual_comparison_result" not in state
    click("clear_gold", 3)
    app.file_uploader(key="gold_upload").upload(gold.name, gold.read_bytes(), "image/gif").run()
    check(3)
    click("run_manual_comparison", 3)
    score = state["manual_comparison_result"]["dice"]
    assert 0 < score < 1
    print("First Dice", round(score, 4), flush=True)
    with patch(
        "ui_agent.run_chat_turn",
        return_value=dict(answer="核对通过", model_used="mock", tool_result=None),
    ) as turn:
        click("explain_gold")
        assert turn.call_count == 1
        call = turn.call_args.kwargs
        assert call["provider"] == "local" and not call["allow_tools"]
        assert f"{score:.4f}" in call["comparison_context"]
        click("chat_gold", 3)
        app.segmented_control(key="check_view").set_value("三模式对比").run()
        check(3)
        next(b for b in app.button if b.label == "运行三模式对比").click().run()
        check(3)
        assert len(state["mode_results"][0]) == 3
        workspace("Agent 对话")
        app.radio(key="agent_backend_selection").set_value("智桥 API").run()
        click("chat_gold", 3)
        click("explain_gold")
        assert turn.call_count == 1, "Cloud call needs explicit user action"
        click("chat_back", 2)
    click("adjust", 1)
    app.radio(key="mode_choice").set_value("快速").run()
    app.slider(key="cutoff").set_value(0.4).run()
    check(1)
    assert state["threshold"] == 0.4
    assert all(k not in state for k in ("segment_result", "manual_comparison_result", "mode_results"))
    click("run_segmentation", 2)
    assert first_file.is_file() and Path(state["segment_result"]["prediction_path"]) != first_file
    workspace("运行记录")
    assert len(state["runs"]) == 2
    workspace("图像分割")
    click("new_picture", 0)
    assert "label" not in state and "segment_result" not in state
    click("use_sample", 1)
    assert state["photo"].name == image.name
    print("B17 workflow passed")


if __name__ == "__main__":
    run()
