"""Automated Regression Test Suite for ScamShield Edge v2.4 (compatible with both `unittest` and `pytest`).

Guards against recurrence of all architectural, security, format, and evaluation bugs
identified in `scamshield_review.md`:
1. Cross-hardware ONNX model fallback & CPU `ConvInteger` avoidance (#1)
2. Atomic `.part` model download & partial/corrupted file detection (#7)
3. Adversarial text normalization (spaces, Simplified Chinese, zero-width, full-width, paraphrases)
   + 165 anti-fraud advisory negation disambiguation (#2)
4. Unified URL extraction & domain phishing inspector (`@` credential spoofing, arbitrary TLDs,
   zero false positives on `linebank.com.tw`, `esunbank.com`, `sketchup.com`, `post.ch`) (Section 3)
5. Flat digital UI vs textured synthetic document guard + standalone voice auxiliary cap (#3 & Section 3)
6. `.m4a` (AAC) LINE voice decoding via bundled ffmpeg + long-call uniform timeline sampling (#5 & Section 3)
7. Localhost-default security gate, strict CORS/Origin blocking, tokenized LAN pairing, audit history
   LAN isolation, CSV formula escaping, and EXIF portrait orientation transpose (#4 & Section 4)
"""

from __future__ import annotations

import asyncio
import gc
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.agent_orchestrator import ScamVerificationAgent, _is_flat_digital_ui_screenshot
from backend.agent_tools import OFFICIAL_WHITELIST_SUFFIXES as TOOLS_WHITELIST
from backend.audit_logger import _csv_safe_cell
from backend.ocr_engine import OFFICIAL_WHITELIST_SUFFIXES as OCR_WHITELIST, OfflineOcrEngine
from backend.risk_scale import prob_to_risk_level, score_100_to_risk_level
from backend.text_normalizer import normalize_scam_text
from backend.url_forensics import extract_urls, inspect_urls_tool, is_official_url
from desktop_app import is_model_file_valid


class TestTextAndUrlForensics(unittest.TestCase):
    """Fast, pure-CPU unit tests for text normalization, scam rules, and URL forensics."""

    def test_adversarial_text_normalization_and_paraphrases(self) -> None:
        variants = [
            "我是台北地檢署檢察官，你涉嫌洗錢案，請把存款轉到安全監管帳戶",
            "我是 台北 地檢署 檢察官，你 涉嫌 洗錢案，請把 存款 轉到 安全 監管 帳戶",
            "我是台北地检署检察官，你涉嫌洗钱案，请把存款转到安全监管账户",
            "我是台\u200b北地檢\u200c署檢\ufeff察官，你涉\u2060嫌洗錢案，請把存款轉到安\u00ad全監管帳戶",
            "這裡是警察局，你的帳戶被拿去做非法金流…要把錢移到我們指定的帳號，不然會被拘提",
        ]
        for msg in variants:
            res = OfflineOcrEngine.analyze_text_indicators(msg)
            self.assertGreaterEqual(
                res["text_risk_score_100"],
                50.0,
                f"Expected >= 50 HIGH/CRITICAL for variant: {msg!r}, got {res}",
            )
            self.assertIn(res["risk_level"], {"HIGH", "CRITICAL"})

    def test_legitimate_advisories_and_daily_money_talk_zero_false_positive(self) -> None:
        benign_messages = [
            "【165反詐騙宣導】檢察官與警察局絕不會要求民眾將存款轉入安全監管帳戶或做視訊筆錄，如有疑慮請撥打165查證！",
            "【司法院國民法官宣導】法院不會要求民眾匯款或提供提款卡密碼，詳見 https://www.judicial.gov.tw",
            "昨晚系上聚餐燒肉我先刷卡付掉了，大家一個人轉帳650元到我台新帳戶012345678901喔！",
            "媽我晚上七點回家吃飯喔，順便幫你買鮮奶和水果。",
        ]
        for msg in benign_messages:
            res = OfflineOcrEngine.analyze_text_indicators(msg)
            self.assertLess(
                res["text_risk_score_100"],
                25.0,
                f"Expected LOW (<25) for legitimate message: {msg!r}, got {res}",
            )
            self.assertEqual(res["risk_level"], "LOW")

    def test_url_whitelist_no_false_positives_on_legit_domains(self) -> None:
        legit_urls = [
            "https://www.linebank.com.tw",
            "https://www.esunbank.com",
            "https://www.sketchup.com",
            "https://www.post.ch",
            "https://www.washingtonpost.com/tech",
            "https://165.npa.gov.tw",
        ]
        report = inspect_urls_tool(legit_urls)
        for finding in report["findings"]:
            self.assertEqual(
                finding["risk_score"],
                0.0,
                f"Legitimate URL falsely penalized: {finding}",
            )

    def test_at_credential_spoofing_and_arbitrary_tlds_caught(self) -> None:
        text = (
            "請立即登入 https://cathaybk.com.tw@evil.com/x 或備用站 cathay-secure.info "
            "以及 esun-verify.ru/login 驗證（附件 photo.jpg 與 voice.m4a）"
        )
        urls = extract_urls(text)
        self.assertIn("https://cathaybk.com.tw@evil.com/x", urls)
        self.assertIn("cathay-secure.info", urls)
        self.assertIn("esun-verify.ru/login", urls)
        self.assertNotIn("photo.jpg", urls)
        self.assertNotIn("voice.m4a", urls)

        self.assertFalse(is_official_url("https://cathaybk.com.tw@evil.com/x"))
        rep = inspect_urls_tool(urls)
        by_url = {f["url"]: f for f in rep["findings"]}
        self.assertGreaterEqual(by_url["https://cathaybk.com.tw@evil.com/x"]["risk_score"], 65.0)
        self.assertEqual(by_url["https://cathaybk.com.tw@evil.com/x"]["host"], "evil.com")
        self.assertGreaterEqual(by_url["cathay-secure.info"]["risk_score"], 45.0)
        self.assertGreaterEqual(by_url["esun-verify.ru/login"]["risk_score"], 30.0)

    def test_single_source_of_truth_whitelist_and_risk_scale(self) -> None:
        self.assertEqual(OCR_WHITELIST, TOOLS_WHITELIST)
        self.assertEqual(score_100_to_risk_level(80.0), prob_to_risk_level(0.80))
        self.assertEqual(score_100_to_risk_level(55.0), prob_to_risk_level(0.55))
        self.assertEqual(score_100_to_risk_level(30.0), prob_to_risk_level(0.30))
        self.assertEqual(score_100_to_risk_level(10.0), prob_to_risk_level(0.10))


class TestArchitectureAndDownloadGuards(unittest.TestCase):
    """Tests flat-UI vs fake-document guard, standalone voice cap, and partial download rejection."""

    def test_flat_ui_vs_textured_document_guard(self) -> None:
        # 1. Pure flat chat UI screenshot
        flat_ui = Image.new("RGB", (400, 400), (245, 247, 250))
        draw = ImageDraw.Draw(flat_ui)
        draw.rectangle([(20, 30), (360, 80)], fill=(255, 255, 255))
        is_ui, ratio_ui = _is_flat_digital_ui_screenshot(flat_ui)
        self.assertTrue(is_ui, f"Expected flat UI True, got ratio={ratio_ui}")

        # 2. Textured synthetic/photographed document (continuous background noise/gradient)
        rng = np.random.default_rng(42)
        noisy_arr = np.clip(160 + rng.normal(0, 18, (400, 400, 3)), 0, 255).astype(np.uint8)
        textured_doc = Image.fromarray(noisy_arr)
        is_ui_doc, ratio_doc = _is_flat_digital_ui_screenshot(textured_doc)
        self.assertFalse(is_ui_doc, f"Expected textured document False, got ratio={ratio_doc}")

    def test_standalone_voice_auxiliary_cap_vs_multimodal_amplification(self) -> None:
        # Standalone moderately high voice without text/URL/vision -> capped at MEDIUM (<= 48.0)
        solo_score, _, solo_notes = ScamVerificationAgent._fuse_multimodal_risk(
            vision_score=None, audio_score=65.0, text_score=0.0, url_score=None
        )
        self.assertLessEqual(solo_score, 48.0)
        self.assertEqual(score_100_to_risk_level(solo_score), "MEDIUM")
        self.assertTrue(any("語音輔助訊號保護" in n for n in solo_notes))

        # Same voice paired with scam text -> full multimodal CRITICAL amplification
        multi_score, _, _ = ScamVerificationAgent._fuse_multimodal_risk(
            vision_score=None, audio_score=65.0, text_score=65.0, url_score=None
        )
        self.assertGreaterEqual(multi_score, 75.0)
        self.assertEqual(score_100_to_risk_level(multi_score), "CRITICAL")

    def test_partial_download_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            truncated = Path(td) / "model_fp16.onnx"
            truncated.write_bytes(b"corrupted_partial_bytes")
            self.assertFalse(is_model_file_valid(truncated, min_valid_bytes=20_000_000))


class TestModelFallbackM4aAndSecurityGate(unittest.TestCase):
    """Integration tests (loaded sequentially with explicit memory cleanup for 16 GB RAM safety)."""

    def test_cpu_model_fallback_and_m4a_timeline(self) -> None:
        from backend.audio_engine import AudioDeepfakeEngine
        from backend.deepfake_engine import MODELS_DIR, OnnxForensicClassifier

        # 1. Requesting missing filename or INT8 on pure CPU must fall back cleanly to FP16 without ConvInteger crash
        clf = OnnxForensicClassifier(
            MODELS_DIR / "deepfake_v2",
            "model_int8.onnx",
            prefer_gpu=False,
            fake_index_override=0,
        )
        self.assertEqual(clf.model_path.name, "model_fp16.onnx")
        self.assertEqual(clf.active_provider, "CPUExecutionProvider")
        del clf
        gc.collect()

        # 2. LINE .m4a (AAC) decoding + 35s uniform timeline sampling
        aud_eng = AudioDeepfakeEngine(onnx_filename="model_fp16.onnx", prefer_gpu=True)
        sr = 16000
        t = np.linspace(0.0, 35.0, sr * 35, endpoint=False, dtype=np.float32)
        sig = (0.2 * np.sin(2 * np.pi * 200.0 * t)).astype(np.float32)
        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "in.wav"
            m4a_p = Path(td) / "line_msg.m4a"
            sf.write(str(wav_p), sig, sr)
            proc = subprocess.run(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", str(wav_p), "-c:a", "aac", str(m4a_p)],
                capture_output=True,
                timeout=25,
            )
            self.assertEqual(proc.returncode, 0)
            res = aud_eng.analyze_audio_bytes(m4a_p.read_bytes(), max_chunks=4, chunk_sec=5.0)
            self.assertEqual(res["decoder"], "ffmpeg_aac_m4a")
            self.assertEqual(res["sampling_mode"], "uniform_timeline_sample")
            self.assertGreaterEqual(res["chunk_results"][-1]["end_sec"], 33.0)
        del aud_eng
        gc.collect()

    def test_security_middleware_exif_and_csv_escaping(self) -> None:
        from backend.main import _LAN_STATE, _safe_open_image, app

        self.assertEqual(_csv_safe_cell("=HYPERLINK(\"http://evil\")"), "'=HYPERLINK(\"http://evil\")")

        # EXIF Orientation=6 portrait photo rotated upright
        im = Image.new("RGB", (100, 50), (20, 40, 60))
        exif = im.getexif()
        exif[274] = 6
        buf = io.BytesIO()
        im.save(buf, format="JPEG", exif=exif.tobytes())
        transposed = _safe_open_image(buf.getvalue())
        self.assertEqual(transposed.size, (50, 100))

        async def call_asgi(method: str, path: str, client_ip: str = "127.0.0.1", headers: dict | None = None):
            hdrs = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": method,
                "scheme": "http",
                "path": path,
                "raw_path": path.encode(),
                "query_string": b"",
                "headers": hdrs,
                "client": (client_ip, 50123),
                "server": ("127.0.0.1", 8000),
            }
            msgs = []

            async def recv():
                return {"type": "http.request", "body": b"", "more_body": False}

            async def send(m):
                msgs.append(m)

            await app(scope, recv, send)
            start_msg = next(m for m in msgs if m["type"] == "http.response.start")
            rh = {k.decode().lower(): v.decode() for k, v in start_msg["headers"]}
            return start_msg["status"], rh

        async def verify_gate() -> None:
            # External web origin blocked from reading/clearing local audit history
            st1, rh1 = await call_asgi("GET", "/api/audit/recent", "127.0.0.1", {"Origin": "https://malicious.site"})
            self.assertEqual(st1, 403)
            self.assertNotIn("access-control-allow-origin", rh1)

            # LAN IP blocked by default, requires token when paired, and can NEVER read audit history
            _LAN_STATE["enabled"] = False
            st2, _ = await call_asgi("GET", "/api/health", "192.168.1.77")
            self.assertEqual(st2, 403)

            _LAN_STATE["enabled"] = True
            _LAN_STATE["token"] = "unit_test_pair_token"
            _LAN_STATE["lan_ip"] = "192.168.1.10"
            try:
                st3, _ = await call_asgi("GET", "/api/health", "192.168.1.77")
                self.assertEqual(st3, 401)
                st4, _ = await call_asgi("GET", "/api/health", "192.168.1.77", {"X-ScamShield-Token": "unit_test_pair_token"})
                self.assertEqual(st4, 200)
                st5, _ = await call_asgi("GET", "/api/audit/recent", "192.168.1.77", {"X-ScamShield-Token": "unit_test_pair_token"})
                self.assertEqual(st5, 403)
            finally:
                _LAN_STATE["enabled"] = False
                _LAN_STATE["token"] = ""

        asyncio.run(verify_gate())


if __name__ == "__main__":
    unittest.main()
