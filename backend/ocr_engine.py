"""Offline Traditional Chinese Screenshot OCR & Taiwan 165 Scam Indicator Extractor (RapidOCR ONNX)."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

# Curated Taiwan 165 Anti-Fraud high-risk scam phrase categories
SCAM_RULES: dict[str, dict] = {
    "fake_investment": {
        "label_zh": "假投資／飆股帶單",
        "weight": 28,
        "keywords": [
            "飆股", "老師帶單", "內線消息", "保證獲利", "穩賺不賠", "高報酬", "出金",
            "入金", "補繳保證金", "解凍費", "抽中股票", "申購中籤", "助教", "投顧老師",
            "LINE群", "加賴", "加LINE", "私訊老師", "VIP群", "USDT", "泰達幣", "冷錢包",
        ],
    },
    "impersonation_authority": {
        "label_zh": "假檢警／公務機關監管",
        "weight": 35,
        "keywords": [
            "檢察官", "地檢署", "刑事局", "165專線", "監管帳戶", "安全帳戶", "凍結帳戶",
            "涉嫌洗錢", "偵查不公開", "傳票", "羈押", "公證帳戶", "資金清查", "視訊做筆錄",
        ],
    },
    "atm_installment_fraud": {
        "label_zh": "解除分期付款／假客服",
        "weight": 30,
        "keywords": [
            "解除分期", "重複扣款", "操作ATM", "網銀轉帳", "認證碼", "驗證碼",
            "誤設批發商", "高級會員扣費", "取消扣款", "金管會驗證", "客服專員",
        ],
    },
    "urgency_and_secrecy": {
        "label_zh": "高壓催促／要求保密",
        "weight": 18,
        "keywords": [
            "限時", "馬上匯款", "立刻轉帳", "今天截止", "不要告訴家人", "千萬不能說",
            "切勿告知銀行", "行員問就說裝潢", "否則將凍結", "最後名額",
        ],
    },
    "phishing_lure": {
        "label_zh": "釣魚簡訊／假補助／假包裹",
        "weight": 24,
        "keywords": [
            "點此領取", "立即驗證", "帳戶異常", "停權通知", "罰單逾期", "水費逾期",
            "電費未繳", "ETC欠費", "包裹無法派送", "重新填寫地址", "普發補助",
        ],
    },
}

URL_PATTERN = re.compile(
    r"(?:https?://)?(?:www\.)?[a-zA-Z0-9-]{2,}\.(?:com|net|org|tw|cc|xyz|top|vip|club|shop|site|online|app|me|io|ly|gl|link|click)(?:/[^\s\u4e00-\u9fff]*)?",
    re.IGNORECASE,
)
TW_PHONE_PATTERN = re.compile(r"(?:\+?886[-\s]?|0)(?:9\d{2}[-\s]?\d{3}[-\s]?\d{3}|[2-8][-\s]?\d{3,4}[-\s]?\d{4})")
BANK_ACCOUNT_PATTERN = re.compile(r"(?<!\d)\d{10,16}(?!\d)")
SUSPICIOUS_TLDS = (".xyz", ".top", ".vip", ".club", ".click", ".link", ".cc", ".shop", ".site", ".online")
SHORTENER_DOMAINS = ("bit.ly", "tinyurl.com", "reurl.cc", "pse.is", "lihi", "t.co", "goo.gl", "cutt.ly")


@dataclass
class OcrLine:
    text: str
    confidence: float
    bbox: list[list[float]]


class OfflineOcrEngine:
    """100% offline PaddleOCR-v4 ONNX engine via RapidOCR (~15 MB) + Taiwan 165 scam parser."""

    def __init__(self):
        self.ocr = RapidOCR()

    def extract_text(self, image: Image.Image) -> tuple[list[OcrLine], str, float]:
        t0 = time.perf_counter()
        arr = np.asarray(image.convert("RGB"))
        result, _ = self.ocr(arr)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        lines: list[OcrLine] = []
        if result:
            for item in result:
                box, text, conf = item[0], str(item[1]).strip(), float(item[2])
                if text:
                    lines.append(OcrLine(text=text, confidence=round(conf, 4), bbox=box))

        full_text = "\n".join(ln.text for ln in lines)
        return lines, full_text, elapsed_ms

    @staticmethod
    def analyze_text_indicators(text: str) -> dict:
        """Analyze extracted or raw text for Taiwan 165 scam patterns, URLs, phones, and accounts."""
        normalized = text.strip()
        urls = sorted(set(URL_PATTERN.findall(normalized)))
        phones = sorted(set(TW_PHONE_PATTERN.findall(normalized)))
        accounts = sorted(set(BANK_ACCOUNT_PATTERN.findall(normalized)))

        matched_categories: list[dict] = []
        raw_score = 0

        for cat_id, rule in SCAM_RULES.items():
            hits = [kw for kw in rule["keywords"] if kw.lower() in normalized.lower()]
            if hits:
                # Scale score by category weight + extra hits
                cat_score = min(rule["weight"] + (len(hits) - 1) * 6, rule["weight"] + 18)
                raw_score += cat_score
                matched_categories.append(
                    {
                        "category_id": cat_id,
                        "label_zh": rule["label_zh"],
                        "matched_keywords": hits,
                        "contribution": cat_score,
                    }
                )

        suspicious_urls: list[dict] = []
        for u in urls:
            low = u.lower()
            reasons = []
            if any(low.endswith(tld) or (tld + "/") in low for tld in SUSPICIOUS_TLDS):
                reasons.append("高風險非常用頂級網域 (TLD)")
            if any(sd in low for sd in SHORTENER_DOMAINS):
                reasons.append("短網址隱藏真實目的地")
            if low.startswith("http://"):
                reasons.append("未加密 HTTP 連線")
            if reasons:
                raw_score += 15
                suspicious_urls.append({"url": u, "reasons": reasons})

        if accounts and matched_categories:
            raw_score += 12

        risk_score = min(100.0, float(raw_score))
        if risk_score >= 70:
            risk_level = "CRITICAL"
        elif risk_score >= 45:
            risk_level = "HIGH"
        elif risk_score >= 20:
            risk_level = "MEDIUM"
        else:
            risk_level = "LOW"

        return {
            "text_risk_score_100": round(risk_score, 1),
            "risk_level": risk_level,
            "matched_categories": matched_categories,
            "urls": urls,
            "suspicious_urls": suspicious_urls,
            "phone_numbers": phones,
            "possible_bank_accounts": accounts,
        }

    def analyze_screenshot(self, image: Image.Image) -> dict:
        lines, full_text, ocr_ms = self.extract_text(image)
        indicators = self.analyze_text_indicators(full_text)
        return {
            "ocr_latency_ms": ocr_ms,
            "line_count": len(lines),
            "extracted_text": full_text,
            "lines": [
                {"text": ln.text, "confidence": ln.confidence}
                for ln in lines
            ],
            "scam_analysis": indicators,
        }
