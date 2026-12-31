"""Desktop (Python) and phone (JS) text engines must agree on the shared cases in text_scam_cases.json."""

import json
import shutil
import subprocess
import unittest
from pathlib import Path

from backend.ocr_engine import OfflineOcrEngine

ROOT = Path(__file__).resolve().parent.parent
CASES = json.loads((ROOT / "tests" / "text_scam_cases.json").read_text(encoding="utf-8"))
JS_RUNNER = """
global.window = {};
require(process.argv[1]);
const msgs = JSON.parse(require("fs").readFileSync(0, "utf8"));
console.log(JSON.stringify(msgs.map((m) => window.ScamShieldOffline.analyzeTextOffline(m).final_risk_score_100)));
"""


def desktop_scores(messages: list[str]) -> list[float]:
    return [OfflineOcrEngine.analyze_text_indicators(m)["text_risk_score_100"] for m in messages]


def phone_scores(messages: list[str]) -> list[float]:
    out = subprocess.run(
        ["node", "-e", JS_RUNNER, str(ROOT / "docs" / "mobile_offline_engine.js")],
        input=json.dumps(messages), capture_output=True, text=True, encoding="utf-8", check=True, timeout=30,
    )
    return json.loads(out.stdout)


class TestTextScamCoverage(unittest.TestCase):
    def check(self, scorer) -> None:
        cases = CASES["regression"]
        for msg, score in zip(cases["scam"], scorer(cases["scam"])):
            with self.subTest(scam=msg):
                self.assertGreaterEqual(score, 50.0)
        for msg, score in zip(cases["legit"], scorer(cases["legit"])):
            with self.subTest(legit=msg):
                self.assertLess(score, 25.0)

    def test_desktop_engine(self) -> None:
        self.check(desktop_scores)

    @unittest.skipUnless(shutil.which("node"), "node is needed to run the phone engine")
    def test_phone_engine(self) -> None:
        self.check(phone_scores)

    def test_phone_engine_copies_are_identical(self) -> None:
        name = "mobile_offline_engine.js"
        self.assertEqual((ROOT / "docs" / name).read_bytes(), (ROOT / "frontend" / name).read_bytes())


if __name__ == "__main__":
    unittest.main()
