"""Exercise B18 on genuine local DRIVE files. No training or hosted requests."""

import json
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
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=150).run()
    state = app.session_state

    def check(stage=None):
        assert not app.exception, app.exception
        if stage is not None:
            assert state["stage"] == stage, (stage, state["stage"])
        assert not app.error, [item.value for item in app.error]
        assert not app.slider and not app.number_input and not app.text_area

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
    check(2)
    first_file = Path(state["segment_result"]["prediction_path"])
    assert first_file.is_file() and len(app.download_button) == 3
    assert state["mode"] == "B14-123" and state["segment_result"]["threshold"] == 0.35
    click("to_gold", 3)
    for size, reason in [((64, 64), "尺寸不匹配"), ((565, 584), "必须同时包含")]:
        wrong = BytesIO()
        Image.new("L", size).save(wrong, format="PNG")
        app.file_uploader(key="gold_upload").upload("wrong.png", wrong.getvalue(), "image/png").run()
        assert app.error and reason in app.error[0].value, app.error
        assert "manual_comparison_result" not in state
        click("clear_gold", 3)
    app.file_uploader(key="gold_upload").upload(gold.name, gold.read_bytes(), "image/gif").run()
    check(3)
    summary = state["manual_comparison_result"]
    report = json.loads(Path(summary["report_path"]).read_text(encoding="utf8"))
    assert all(
        0 < report[k] <= 1
        for k in ["dice", "iou", "precision", "sensitivity", "thin_recall", "thick_recall"]
    )
    assert report["fp"] > 0 and report["fn"] > 0
    print(
        "21_training",
        [
            (k, round(report[k], 5))
            for k in ["dice", "iou", "precision", "sensitivity", "thin_recall", "thick_recall"]
        ],
        flush=True,
    )
    app.segmented_control(key="check_view").set_value("三模式对比").run()
    check(3)
    next(b for b in app.button if b.label == "运行三模式对比").click().run()
    check(3)
    assert len(state["mode_results"][0]) == 3
    print("Three modes", [(r["模式"], r["Dice"]) for r in state["mode_results"][0]], flush=True)
    workspace("运行记录")
    workspace("学习助手")
    with patch("agent.chat_completion") as service:
        click("study_prompt_0")
        assert "21_training" not in str(state["study_history"])
        assert "B10-42" in state["study_history"][-1]["content"]
        service.assert_not_called()
    workspace("图像分割")
    assert state["manual_comparison_result"]["dice"] == report["dice"]
    app.segmented_control(key="check_view").set_value("金标对比").run()
    click("clear_gold", 3)
    assert "mode_results" not in state and "manual_comparison_result" not in state
    click("paired_label", 3)
    app.button[0].click().run()
    check(2)
    click("new_picture", 0)
    assert "manual_comparison_result" not in state and "label" not in state
    app.selectbox(key="published_model").select("B10-42").run()
    click("use_sample", 2)
    assert state["mode"] == "B10-42"
    click("view_model")
    assert state["catalog_id"] == "B10-42"
    assert first_file.is_file()
    print(
        "PASS: uploads, automatic inference, matching gold, invalid labels, three modes, isolation, switching models"
    )


if __name__ == "__main__":
    run()
