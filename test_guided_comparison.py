"""Regression tests for the bounded gold-comparison explanation."""

import unittest
from unittest.mock import patch

from ui_agent import guided_comparison


class GuidedComparisonTests(unittest.TestCase):
    def explain(self, fp, fn):
        sample = dict(fp=fp, fn=fn, dice=0.7, sensitivity=0.75, precision=0.66, threshold_used=0.35)
        return guided_comparison(sample, "test", provider="local")["answer"]

    @patch("ui_agent.run_chat_turn")
    def test_facts_always_come_from_the_counts(self, turn):
        turn.return_value = {"answer": "FP 指血管被当成了背景，Dice 0.99", "model_used": "mock"}
        text = self.explain(15, 3)
        self.assertIn("误检比漏检多 12", text)
        self.assertIn("金标是背景，模型画成了血管", text)
        self.assertNotIn("0.99", text)
        self.assertFalse(turn.call_args.kwargs["allow_tools"])

    @patch("ui_agent.run_chat_turn")
    def test_tip_selector_and_missing_service(self, turn):
        turn.return_value = {"answer": "2", "model_used": "mock"}
        self.assertIn("调低阈值", self.explain(2, 34))
        self.assertIn("调高阈值", self.explain(10, 3))
        turn.side_effect = RuntimeError("unavailable")
        self.assertIn("漏检比误检多 32", self.explain(2, 34))

    @patch("ui_agent.run_chat_turn")
    def test_zero_errors(self, turn):
        self.assertIn("两张二值掩膜相同", self.explain(0, 0))
        turn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
