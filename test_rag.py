"""Offline unit checks for the public knowledge snapshot and read-only chat."""

import unittest
from unittest.mock import patch

from evaluate_rag import cases
from rag import Engine, NO_TEST, REFUSAL, scope
from rag_chat import answer_question, is_abstention, supported


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.engine = Engine()
        self.engine.failure = "test without optional vector models"
        self.engine.cache = None
        self.docs = self.engine.docs

    def ask(self, q, **kwargs):
        return answer_question(q, engine=self.engine, **kwargs)

    def test_snapshot(self):
        self.assertEqual(len(self.docs), 97)
        for doc in self.docs.values():
            self.assertNotRegex(str(doc), r"(?i)[c-z]:\\|sk-[A-Za-z0-9]{8}|Bearer |\.env\b")
        dev, test = cases("dev"), cases("test")
        self.assertFalse({d["question"] for d in dev} & {d["question"] for d in test})
        extra = cases("extra")
        self.assertEqual(len({d["question"] for d in dev + test + extra}), 72)
        for case in dev + test + extra:
            for k in filter(None, case["evidence"].split(";")):
                self.assertIn(k, self.docs)

    def test_scope_and_folds(self):
        self.assertEqual(self.ask("B1 的 Dice")["sources"][0]["id"], "B1")
        self.assertEqual(self.ask("B11 单次和五折的 Dice")["sources"][1]["id"], "B12")
        self.assertEqual(self.ask("B13 第四折集成 Dice")["sources"][0]["id"], "B13-F4")
        for q in ("B100 的得分", "B12 第9折", "B8 五折的 Dice", "B12 患者用药", "B11 外部医院 Dice"):
            self.assertEqual(self.ask(q)["content"], REFUSAL)

    def test_no_fake_test_accuracy(self):
        for q in ("B14 Dice 是多少", "B14 的测试集 IoU", "最终模型在测试集上的 AP"):
            self.assertEqual(self.ask(q)["content"], NO_TEST)
        self.assertIsNone(scope("B14 测试图生成了多少张掩膜", self.docs)[0])

    def test_offline_numbers(self):
        r = self.ask("B11 单次和五折的 Dice")
        self.assertIn("0.73713", r["content"])
        self.assertIn("0.76084", r["content"])
        self.assertEqual(r["retrieval"]["method"], "BM25 降级")
        self.assertIn("0.78640", self.ask("B12 第三折的 B11 Dice")["content"])

    def test_citation_and_number_filter(self):
        docs = [self.docs["B11"]]
        self.assertTrue(supported("B11 得到 0.73713 [1]", docs))
        for text in ("0.73713", "错误[0]", "错误[2]", "0.98765[1]", "B0 结果[1]"):
            self.assertFalse(supported(text, docs))
        self.assertTrue(is_abstention("资料不足。"))
        self.assertFalse(is_abstention("已经编造了答案。[1] 资料不足。"))

    @patch("rag_chat.chat_completion")
    def test_no_tool_or_history(self, mock):
        self.ask("B14 独立测试得分", settings={"provider": "local"})
        mock.assert_not_called()
        mock.return_value = {"choices": [{"message": {"content": "未知的 0.99199 [42]"}}]}
        result = self.ask("B2 旋转范围是多少", settings={"provider": "local"})
        self.assertNotIn("0.99199", result["content"])
        self.assertIn("展示原文", result["route"])
        self.assertNotIn("tools", mock.call_args.kwargs)
        self.assertEqual(len(mock.call_args.args[0]), 2)
        mock.side_effect = RuntimeError("sensitive backend message")
        result = self.ask("B2 旋转范围是多少", settings={"provider": "local"})
        self.assertNotIn("sensitive", result["content"])
        self.assertIn("不可用", result["route"])

    @patch("rag_chat.chat_completion")
    def test_concepts_are_grounded(self, mock):
        retrieval = dict(ids=["fov", "rag"], denial=None, method="guarded")
        result = answer_question(
            "怎么排除黑底区域", engine=self.engine, settings={"provider": "local"}, retrieval=retrieval
        )
        mock.assert_not_called()
        self.assertIn("FOV", result["content"])
        self.assertEqual(len(result["sources"]), 1)
        self.assertTrue(all(k.startswith("B15-") for k in scope("三模式如何选择", self.docs)[2]))

    def test_ui_mode_names(self):
        result = self.ask("三模式中哪个输入是512", retrieval={"ids": ["B15-P1"], "denial": None})
        self.assertIn("原始模式", result["content"])
        self.assertIn("512", result["content"])

    def test_cache_contents(self):
        class Memory:
            def __init__(self):
                self.records = {}

            def get(self, key):
                return self.records.get(key)

            def setex(self, key, ttl, data):
                self.ttl = ttl
                self.records[key] = data

        store = self.engine.cache = Memory()
        query = "B8 的 Dice 多少"
        first = self.ask(query)
        self.assertEqual(store.ttl, 3600)
        self.assertNotIn(query, str(store.records))
        self.assertNotIn("Dice", str(store.records))
        second = self.ask(query)
        self.assertEqual(second["content"], first["content"])
        self.assertEqual(second["retrieval"]["cache"], "命中")
        store.records[next(iter(store.records))] = '["B1"]'
        self.assertEqual(self.ask(query)["content"], first["content"])


if __name__ == "__main__":
    unittest.main()
