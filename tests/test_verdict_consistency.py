"""A 'suspicious' verdict must never come with advice saying nothing was found, and LOW must not promise safety."""

import unittest
from unittest.mock import MagicMock

from backend.agent_orchestrator import ScamVerificationAgent
from backend.ocr_engine import OfflineOcrEngine
from tests.test_text_semantic import MODEL_DIR, REWORDED_SCAM


@unittest.skipUnless((MODEL_DIR / "model_int8.onnx").exists(), "run scripts/download_models.py --ensure-all first")
class TestVerdictConsistency(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from backend.text_semantic import TextSemanticEngine

        # Vision and audio are not used for text-only input.
        cls.agent = ScamVerificationAgent(MagicMock(), MagicMock(), OfflineOcrEngine(TextSemanticEngine(MODEL_DIR)))

    def verdict(self, text: str) -> dict:
        return self.agent.investigate(raw_text=text)["verdict"]

    def test_suspicious_text_gets_matching_advice_and_a_reason(self) -> None:
        v = self.verdict(REWORDED_SCAM)
        self.assertEqual(v["risk_level"], "MEDIUM")
        self.assertTrue(v["evidence_bullets_zh"])
        advice = v["playbook"]["attack_stage_zh"] + "".join(v["playbook"]["defense_steps_zh"])
        self.assertNotIn("未偵測到", advice)
        self.assertNotIn("未觀察到", advice)

    def test_rule_hit_without_a_playbook_still_names_the_trick(self) -> None:
        v = self.verdict("媽我手機摔壞了這是新號碼，先幫我轉三萬給同學，晚點還你")
        self.assertEqual(v["risk_level"], "HIGH")
        self.assertIn("換號碼", v["playbook"]["name_zh"])
        self.assertNotIn("無法確定", v["headline_zh"])

    def test_low_result_does_not_promise_safety(self) -> None:
        self.assertIn("不代表一定安全", self.verdict("媽我今天加班，晚餐你們先吃")["headline_zh"])


if __name__ == "__main__":
    unittest.main()
