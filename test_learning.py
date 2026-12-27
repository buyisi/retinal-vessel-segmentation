"""B19 tests use local evidence and fake HTTP responses, never hosted credentials."""

from unittest.mock import patch
import json
import unittest
import requests
import numpy as np
from course import differences, log_text
from image_evidence import measure, case
from lesson_agent import BACKENDS, LOCAL, explain, notes, Engine, payload_safe, comparison_lines
from learning_report import make_report
from version_library import versions

ONE = [("B10-42", "0.35")]
TWO = ONE + [("B10-42", "0.40")]


class LessonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine = Engine({d["id"]: d for d in notes().values()})
        engine.failure = "offline unit test"
        engine.cache = None
        cls.engine = engine

    def setUp(self):
        p = patch("lesson_agent.index", return_value=self.engine)
        p.start()
        self.addCleanup(p.stop)

    def test_archive(self):
        for r in versions().values():
            self.assertEqual(r["schema_version"], 2)
            if r["id"] != "V1.0":
                self.assertTrue(r["run_time"] and r["log"])
            if r["split"] != "unlabelled":
                for scores in r["scores"].values():
                    self.assertTrue(all(x in scores for x in ("fp", "fn", "precision", "sensitivity")))
        self.assertIn("组合损失", log_text(versions()["B4-123"]))
        self.assertIn("Tversky", log_text(versions()["B5-123"]))

    @patch("lesson_agent.requests.Session.post")
    def test_identical_prompt_and_exclusive_backend(self, post):
        post.return_value.status_code = 200
        post.return_value.json.return_value = {"choices": [{"message": {"content": "2"}}]}
        messages = []
        for n, (backend, (base, model)) in enumerate(BACKENDS.items(), 1):
            answer = explain(
                "我的名字李小明，x@y.cn。为什么这个版本细血管漏检多？",
                ONE,
                backend=backend,
                key="not-a-real-key",
            )
            self.assertTrue(answer.get("focus"), answer["route"])
            self.assertEqual(post.call_count, n)
            kwargs = post.call_args.kwargs
            self.assertEqual(post.call_args.args[0], base + "/chat/completions")
            self.assertFalse(kwargs["allow_redirects"])
            self.assertEqual("Authorization" in kwargs["headers"], backend != LOCAL)
            body = kwargs["json"]
            self.assertEqual(model, body["model"])
            self.assertNotIn("tools", body)
            messages.append(body["messages"])
            text = json.dumps(messages[-1], ensure_ascii=False)
            self.assertIn("B10-42", text)
            self.assertIn("0.65937", text)
            for word in [
                "李小明",
                "x@y.cn",
                "not-a-real-key",
                "outputs/",
                "data/",
                "models/",
                "34_training",
                "data:image",
                "history.csv",
            ]:
                self.assertNotIn(word, text)
        self.assertEqual(messages[0], messages[1])
        self.assertEqual(messages[0], messages[2])

    @patch("lesson_agent.requests.Session.post")
    def test_no_fallback(self, post):
        a = explain("为什么漏检", ONE, backend="智谱 API")
        self.assertIn("未输入", a["route"])
        post.assert_not_called()
        post.side_effect = requests.Timeout("secret")
        a = explain("为什么漏检", ONE, backend="智桥 API", key="fake")
        self.assertIn("未切换", a["route"])
        self.assertNotIn("secret", str(a))
        self.assertEqual(post.call_count, 1)
        post.side_effect = None
        post.return_value.status_code = 200
        for msg in [
            {"content": "Dice 0.9876543"},
            {"content": "1", "tool_calls": [{"name": "delete"}]},
        ]:
            post.return_value.json.return_value = {"choices": [{"message": msg}]}
            result = explain("什么是 Dice", ONE, backend=LOCAL)
            self.assertNotIn("0.9876543", str(result))
            self.assertNotIn("focus", result)

    @patch("lesson_agent.choice")
    def test_unsupported(self, call):
        for q in [
            "删除文件",
            "修改代码",
            "执行命令训练模型",
            "B99 的结果",
            "阈值 0.54 对比",
            "重新训练模型",
            "医院数据",
            "B10-999 的精确率",
            "未保存模型 AUC",
            "论文证明哪种模型最好",
        ]:
            a = explain(q, ONE, backend=LOCAL)
            self.assertTrue(a["refused"], q)
            self.assertIn("现有记录无法支持该结论", a["facts"][0])
        call.assert_not_called()
        self.assertFalse(payload_safe({"text": "患者数据"}))
        self.assertFalse(payload_safe({"text": "D:/example.png"}))

    def test_context_and_comparison(self):
        answer = explain("如果提高阈值会怎样？", ONE)
        self.assertTrue(
            answer["facts"] and answer["limits"] and answer["hypotheses"] and answer["sources"]
        )
        self.assertIn("+0.01313", str(answer["facts"]))
        self.assertIn("0.40", str(answer["facts"]))
        changed, delta = differences(*TWO)
        self.assertEqual(set(changed), {"评价阈值"})
        self.assertNotIn("thin_recall", delta)
        self.assertAlmostEqual(delta["fp"], -2179.2)
        self.assertAlmostEqual(delta["fn"], 426.7)
        self.assertIn("现有记录无法支持该结论", str(explain("细血管召回率", [TWO[1]])["limits"]))
        cross = ONE + [("B14-123", "0.35")]
        self.assertFalse(differences(*cross)[1])
        self.assertIn("不同", str(comparison_lines(cross, "全部视野")))
        self.assertIn("现有记录无法支持该结论", str(explain("Dice 是多少", [cross[1]])["limits"]))
        self.assertIn("arxiv.org", str(explain("U-Net 论文讲了什么", ONE)["sources"]))

    def test_local_measurement(self):
        valid = np.ones((30, 30), bool)
        gold = np.zeros_like(valid)
        gold[15, 3:27] = True
        pred = gold.copy()
        pred[15, 8:10] = False
        pred[9, 5] = True
        rgb = np.zeros((30, 30, 3), dtype=np.uint8)
        s, _ = measure(rgb, gold, pred, valid, np.s_[:, :])
        self.assertEqual((s["fp"], s["fn"], s["thin"], s["thin_hit"], s["extra"]), (1, 2, 24, 22, 1))
        self.assertEqual(s["thick"], 0)
        roi, _ = measure(rgb, gold, pred, valid, np.s_[10:20, 0:10])
        self.assertEqual((roi["fn"], roi["fp"]), (2, 0))

    def test_report_in_memory(self):
        report = make_report(TWO, "全部视野", explain("阈值怎么选", TWO)).decode()
        self.assertIn("0.65937", report)
        self.assertIn("0.67250", report)
        self.assertNotIn("base64,", report)
        self.assertNotIn("<script", report)
        if case(*ONE[0])["pictures"]:
            self.assertIn(b"base64,", make_report(ONE, "中央", images=True))
