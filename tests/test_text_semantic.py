"""The meaning model may only raise 'suspicious' (MEDIUM), never HIGH, and must not touch clear normal messages."""

import unittest
from pathlib import Path

from backend.ocr_engine import OfflineOcrEngine
from backend.text_semantic import TextSemanticEngine

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "text_semantic"
REWORDED_SCAM = "你的錢在平台被卡住了，要先補一筆才拿得出來，今天不補就會被沒收"


@unittest.skipUnless((MODEL_DIR / "model_int8.onnx").exists(), "run scripts/download_models.py --ensure-all first")
class TestMeaningModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = OfflineOcrEngine(TextSemanticEngine(MODEL_DIR))

    def test_reworded_scam_becomes_medium_only(self) -> None:
        self.assertEqual(self.engine.analyze_text_indicators(REWORDED_SCAM)["risk_level"], "LOW")
        res = self.engine.analyze_text(REWORDED_SCAM)
        self.assertTrue(res["semantic_suspicious"])
        self.assertEqual(res["risk_level"], "MEDIUM")

    def test_rule_hits_keep_their_score(self) -> None:
        msg = "我是台北地檢署檢察官，你涉嫌洗錢案，請把存款轉到安全監管帳戶"
        rules = self.engine.analyze_text_indicators(msg)["text_risk_score_100"]
        self.assertEqual(self.engine.analyze_text(msg)["text_risk_score_100"], rules)

    def test_normal_official_and_empty_messages_stay_low(self) -> None:
        for msg in (
            "媽我今天加班，晚餐你們先吃",
            "【165反詐騙宣導】檢察官與警察局絕不會要求民眾將存款轉入安全監管帳戶，如有疑慮請撥打165查證！",
            "",
            "！！！",
        ):
            with self.subTest(msg=msg):
                self.assertEqual(self.engine.analyze_text(msg)["risk_level"], "LOW")

    def test_scam_inside_a_long_chat_is_still_found(self) -> None:
        chat = "\n".join(["今天天氣不錯，下午去公園走走", "晚餐想吃火鍋，你呢", "昨天那部電影很好看"] * 6 + [REWORDED_SCAM])
        self.assertTrue(self.engine.analyze_text(chat)["semantic_suspicious"])


if __name__ == "__main__":
    unittest.main()
