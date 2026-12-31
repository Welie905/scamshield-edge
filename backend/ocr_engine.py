"""Offline Traditional Chinese Screenshot OCR & Taiwan 165 Scam Text Engine (v2.4).

Enhancements over v2.2:
- Adversarial text normalizer (`backend.text_normalizer`): defeats full-width, zero-width,
  inter-character spaces/dots, and Simplified Chinese evasion tricks before matching.
- Unified URL extraction & `@` spoofing / arbitrary-TLD phishing inspection (`backend.url_forensics`).
- Expanded semantic concept-pair detectors covering colloquial Taiwanese paraphrases
  (e.g. "這裡是警察局，你的帳戶被拿去做非法金流…要把錢移到我們指定的帳號，不然會被拘提").
- Official/Educational Anti-Fraud Advisory disambiguation (prevents false positives on
  legitimate bank/165/police warning notices and finance news).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

import numpy as np
from PIL import Image
from rapidocr_onnxruntime import RapidOCR

from backend.risk_scale import score_100_to_risk_level
from backend.text_normalizer import normalize_scam_text, normalize_url_source_text
from backend.text_semantic import TextSemanticEngine
from backend.url_forensics import (
    HIGH_RISK_TLDS,
    OFFICIAL_WHITELIST_SUFFIXES,
    SHORTENER_DOMAINS,
    extract_urls,
    inspect_urls_tool,
    is_official_url,
)

TW_PHONE_PATTERN = re.compile(r"(?:\+?886[-\s]?|0)(?:9\d{2}[-\s]?\d{3}[-\s]?\d{3}|[2-8][-\s]?\d{3,4}[-\s]?\d{4})")
BANK_ACCOUNT_PATTERN = re.compile(r"(?<!\d)\d{10,16}(?!\d)")

# Backward-compatible aliases
SUSPICIOUS_TLDS = tuple(sorted(HIGH_RISK_TLDS))

# Legitimate educational / anti-fraud warning markers (prevent false alarms on 165/bank/news alerts)
ANTI_FRAUD_ADVISORY_RE = re.compile(
    r"(反詐騙宣導|防詐提醒|防詐小叮嚀|防詐宣導|反詐宣導|防詐講座|防詐系統|宣導.*不會要求|不聽不信不轉帳|"
    r"絕不會要求|絕對不會要求|不會以簡訊要求|不會以電話要求|不會要求.*(?:轉帳|匯款|提供|操作|交付)|"
    r"切勿輕信|切勿將驗證碼提供給他人|如有疑問請致電|如有疑慮請撥打165|若非本人操作請立即|若非本人消費請立即|"
    r"謹防.*詐騙|防範.*詐騙|都是詐騙|常見的.*詐騙手法|反詐小常識|差點被假.*騙到|不要隨便把存摺|(?:不要|請勿|切勿)(?:依照|聽從|聽信)陌生人)",
    re.IGNORECASE,
)

# Structural Semantic Concept-Pair Rules: (rule_id, category_id, label_zh, weight, regex_A, regex_B_optional)
INTENT_PAIR_RULES: list[tuple[str, str, str, int, re.Pattern, re.Pattern | None]] = [
    (
        "fake_stock_subscription",
        "fake_investment",
        "假投資／假中籤補繳交割款",
        56,
        re.compile(r"(抽中|中籤|增資新股|增資股|申購新股|飆股|漲停股|內線標的|私募額度)"),
        re.compile(r"(補繳|補齊|交割款|申購款|私人專戶|指定帳戶|指定專戶|指定的帳號|違約交割|領取|加LINE|加賴|VIP|保證獲利|內線)"),
    ),
    (
        "withdrawal_ransom",
        "fake_investment",
        "假投資／阻擋出金要求補繳保證金或解凍費",
        60,
        re.compile(r"(出金|提領|提現|領回本金|當沖帳戶|資金凍結|帳號填錯|帳戶填錯|異常操作遭鎖定|激活.*會員|解鎖帳戶|信用評分不足)"),
        re.compile(r"(保證金|解凍費|稅金|手續費|財務專戶|驗證資金|驗證金|再入金|入金\d+|充值|補繳|先繳)"),
    ),
    (
        "high_return_crypto_lure",
        "fake_investment",
        "假投資／飆股帶單或虛擬幣套利",
        55,
        re.compile(r"(飆股|必漲|漲停|套利|搬磚|質押挖礦|量化交易|固定收益|日息|高報酬|穩賺不賠|保證獲利|帶單|老師.*帶|代操|無貨源|投顧助教|特約分析師|外資.*通道|操盤團隊|內部漏洞)"),
        re.compile(r"(入金|充值|匯款|轉帳|把錢轉|LINE|加賴|錢包|授權錢包|USDT|泰達幣|群組|名額|APP|註冊|登入|連結|帳戶|帳號|學費|跟單|加碼)"),
    ),
    (
        "authority_asset_seizure",
        "impersonation_authority",
        "假檢警／公務機關監管與拘提恐嚇",
        65,
        re.compile(
            r"(檢察官|地檢署|檢察署|檢察院|法院|地院|高院|刑事警察局|刑事局|刑大|警政署|"
            r"警察局|派出所|分局|警官|警員|員警|公安|調查局|執行署|書記官|檢警|165專線警官|"
            r"健保署|戶政事務所|衛福部|金管會.*科|中華電信法務|偵查不公開)"
        ),
        re.compile(
            r"(洗錢|非法金流|黑錢|人頭戶|人頭帳戶|詐欺共犯|車手|監管|安全帳戶|安全帳號|公證帳戶|公證專戶|"
            r"指定帳戶|指定專戶|指定的帳號|指定帳號|代管帳戶|轉帳公證|羈押|拘提|通緝|收押|逮捕令|傳票|"
            r"凍結|清查|查封|視訊.*筆錄|電話筆錄|線上筆錄|視訊身分認證|提款卡與密碼|領出|把錢移到|"
            r"移轉.*資金|把存款轉|轉接檢察官|轉接165|網銀帳密|嫌疑人|涉案)"
        ),
    ),
    (
        "atm_or_otp_hijack",
        "atm_installment_fraud",
        "解除分期付款／假客服誘導操作 ATM、遠端操控或交出驗證碼",
        62,
        re.compile(
            r"(解除分期|取消分期|重複扣款|重複刷卡|連續扣款|誤設.*批發商|升級為批發商|誤設.*高級會員|"
            r"誤設.*VIP|誤設.*分期|誤設.*團體|誤刷年費|取消扣款|取消扣費|解除設定|臨時驗證帳號|"
            r"三大保障|安全支付|實名認證|金流認證|賣場.*凍結|訂單異常|違規下單)"
        ),
        re.compile(
            r"(ATM|網銀|網路銀行|轉帳|驗證碼|認證碼|OTP|代碼|提款卡|序號|帳號|無卡提款|"
            r"客服連結|掃描QR|銀行專員|退回|信用卡卡號|登入|螢幕分享|遠端協助|AnyDesk|TeamViewer)"
        ),
    ),
    (
        "credential_or_card_mule",
        "urgency_and_secrecy",
        "人頭帳戶／要求交付提款卡、存摺或網銀帳密",
        68,
        re.compile(r"(提款卡|金融卡|存摺|網銀帳密|網路銀行帳密|銀行存摺|自然人憑證)"),
        re.compile(r"(寄出|寄給|超商交貨便|賣貨便寄|交付|提供|提交|金流測試|美化.*金流|代辦貸款|保管室|拍.*身分證|免聯徵)"),
    ),
    (
        "bank_teller_coverup",
        "urgency_and_secrecy",
        "教唆隱瞞行員或家人（極高風險詐騙話術）",
        58,
        re.compile(
            r"(行員問就說|櫃檯問就說|銀行問起就說|別告訴銀行|切勿告知銀行|不要跟銀行說|"
            r"不要告訴家人|千萬不能說|切勿告訴家人|不要告訴任何人|不要告訴同事|別打電話確認|切勿掛斷|不要掛斷)"
        ),
        None,
    ),
    (
        "impersonation_urgent_transfer",
        "urgency_and_secrecy",
        "假親友／假主管急難借款或緊急匯款",
        58,
        re.compile(
            r"(換新手機|換電話號碼|換新號碼|換臨時門號|新LINE|舊手機壞了|猜猜我是誰|我是你.*忘記我|"
            r"出車禍|受傷送醫|急診手術|海關.*扣|違禁品|被警察扣留|總經理|執行長|老闆交代|機密併購|"
            r"急需用錢|急借|急需週轉|緊急借款|緊急通知)"
        ),
        re.compile(
            r"(匯款|轉帳|把錢打到|先墊|先匯|週轉|保證金|手術費|清關費|和解|保釋金|"
            r"代收帳號|朋友帳戶|朋友的帳號|香港帳戶|供應商帳戶|馬上賠|逮捕|0\d{9,15})"
        ),
    ),
    (
        "phishing_urgency_lure",
        "phishing_lure",
        "釣魚簡訊／假政府補助、罰單、稅務、水電或包裹連結",
        54,
        re.compile(
            r"(罰單逾期|罰鍰未繳|燃料費尚未|汽燃費逾期|牌照稅逾期|退稅通知|水費逾期|電費未繳|"
            r"ETC欠費|通行費欠費|停車費逾期|健保費扣款失敗|包裹無法派送|地址不詳.*派送|條碼破損|"
            r"帳戶異常|異常登入|停權通知|帳號已被鎖定|普發補助|紓困補貼|節能補助|租屋補助|"
            r"點數即將|積分即將過期|憑證即將到期|異常刷卡|帳單扣款異常|扣款失敗|違規下單|免費名牌包)"
        ),
        re.compile(r"(點此|點擊|連結|網址|http|立即驗證|線上補繳|線上繳費|線上申辦|重新填寫|補刷|領取|更新|申訴|兌換|認證費)"),
    ),
    (
        "fake_job_task_deposit",
        "fake_investment",
        "假求職／刷單派單或高薪兼職陷阱",
        56,
        re.compile(r"(刷單|派單平台|搶單賺佣|網購評價員|評價員|點讚賺錢|居家打字員|家庭代工|高薪海外客服|東南亞高薪)"),
        re.compile(r"(儲值|充值|墊付|入金|任務|佣金|提款卡|網銀|LINE|APP|免費機票|日領|日薪)"),
    ),
    (
        "remote_screen_share_fraud",
        "atm_installment_fraud",
        "誘導開啟螢幕分享或遠端軟體竊取網銀／驗證碼",
        64,
        re.compile(r"(開啟螢幕分享|LINE螢幕分享|共享螢幕|下載AnyDesk|安裝TeamViewer|遠端桌面協助)"),
        re.compile(r"(網銀|銀行|帳戶|驗證碼|客服|專員|金管會|清查|解除|認證)"),
    ),
    (
        "new_number_money_request",
        "urgency_and_secrecy",
        "假親友／換號碼後開口借錢或代轉帳",
        58,
        re.compile(r"((?:手機|電話).{0,4}(?:摔壞|壞了|壞掉|掉了|不見|進水|送修)|(?:換|新)的?(?:手機|號碼|門號|電話|LINE)|門號換)"),
        re.compile(r"((?:轉|匯|借|墊).{0,6}(?:\d[\d,]*|[一二兩三四五六七八九十百]+)[千萬元塊])"),
    ),
    (
        "gift_card_code_request",
        "urgency_and_secrecy",
        "假主管／親友要求代買點數卡並回傳序號",
        60,
        re.compile(r"(遊戲點數|點數卡|禮物卡|MyCard|GASH|iTunes)"),
        re.compile(r"((?:拍|傳|回傳|報|唸).{0,8}(?:序號|密碼)|(?:序號|密碼).{0,8}(?:拍給|傳給|傳過來|給我|回傳|報給|唸給))"),
    ),
    (
        "fake_installment_error",
        "atm_installment_fraud",
        "假客服／謊稱分期或扣款設定錯誤要求操作 ATM 或網銀",
        62,
        re.compile(r"((?:錯誤|疏失|誤設).{0,16}(?:分期|扣款)|(?:分期|扣款).{0,8}(?:錯誤|誤設))"),
        re.compile(r"(ATM|網銀|網路銀行|提款機)"),
    ),
    (
        "romance_parcel_fee",
        "urgency_and_secrecy",
        "假交友／海外包裹卡關要求付費",
        60,
        re.compile(r"((?:寶貝|親愛的|軍醫|聯合國|敘利亞|戰地|無國界|(?:禮物|包裹).{0,2}給你).*(?:海關|清關|快遞|放行))"),
        re.compile(r"((?:先|需要|幫我).{0,4}(?:繳|付|匯|轉|儲值|支付).{0,8}(?:保證金|押金|訂金|定金|手續費|稅金|關稅|清關費|材料費|保險費|代辦費|開辦費|認證金))"),
    ),
    (
        "identity_theft_transfer_call",
        "impersonation_authority",
        "假冒公務機關／謊稱證件遭冒用並要求保密或轉接",
        62,
        re.compile(r"((?:健保卡|身分證|證件|個資|帳戶).{0,6}(?:盜用|冒用)|(?:盜用|冒用).{0,6}(?:健保卡|身分證|證件|個資|帳戶))"),
        re.compile(r"(轉接|保密|配合調查|(?:不可以|不能|不要|不准).{0,2}告訴)"),
    ),
    (
        "job_upfront_fee",
        "fake_investment",
        "假求職／兼職要求先繳費用",
        58,
        re.compile(r"((?:在家|居家|家庭|手機|兼職|打字|按讚|點讚).{0,15}(?:賺|日領|現領|日薪|佣金))"),
        re.compile(r"(先.{0,4}(?:繳|付|匯|轉|儲值|支付).{0,8}(?:保證金|押金|訂金|定金|手續費|稅金|關稅|清關費|材料費|保險費|代辦費|開辦費|認證金)|(?:保證金|押金|訂金|定金|手續費|稅金|關稅|清關費|材料費|保險費|代辦費|開辦費|認證金).{0,4}先.{0,4}(?:繳|付|匯|轉|儲值|支付))"),
    ),
    (
        "loan_upfront_fee",
        "urgency_and_secrecy",
        "假貸款／撥款前要求先付費用",
        60,
        re.compile(r"(貸款|信貸|紓困|週轉金|撥款)"),
        re.compile(r"(先.{0,4}(?:繳|付|匯|轉|儲值|支付).{0,8}(?:保證金|押金|訂金|定金|手續費|稅金|關稅|清關費|材料費|保險費|代辦費|開辦費|認證金))"),
    ),
    (
        "rental_deposit_before_viewing",
        "urgency_and_secrecy",
        "假租屋／看房前要求先付訂金",
        56,
        re.compile(r"(看房|帶看|租屋|套房|房東)"),
        re.compile(r"(先.{0,4}(?:繳|付|匯|轉|儲值|支付).{0,8}(?:訂金|定金|押金))"),
    ),
    (
        "otp_forward_request",
        "atm_installment_fraud",
        "騙取簡訊驗證碼／盜用 LINE 或帳號",
        62,
        re.compile(r"((?:驗證碼|認證碼).{0,16}(?:傳給我|告訴我|給我|回傳|唸給|截圖給))"),
        None,
    ),
]


# Score given when only the meaning model objects: MEDIUM, "check before you act".
SEMANTIC_ONLY_SCORE = 40.0


def _message_parts(text: str) -> list[str]:
    """Check line by line so one scam line is not drowned out in a long chat; short texts are also read whole."""
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 8]
    whole = text.strip()
    return [whole, *lines] if whole and len(whole) <= 120 else lines


@dataclass
class OcrLine:
    text: str
    confidence: float
    bbox: list[list[float]]


class OfflineOcrEngine:
    """100% offline PaddleOCR-v4 ONNX engine via RapidOCR (~15 MB) + Taiwan 165 scam parser."""

    def __init__(self, semantic: TextSemanticEngine):
        self.ocr = RapidOCR()
        self.semantic = semantic

    def extract_text(self, image: Image.Image, max_side: int = 1280) -> tuple[list[OcrLine], str, float]:
        t0 = time.perf_counter()
        rgb = image.convert("RGB")
        if max(rgb.width, rgb.height) > max_side:
            scale = max_side / float(max(rgb.width, rgb.height))
            rgb = rgb.resize(
                (max(1, int(round(rgb.width * scale))), max(1, int(round(rgb.height * scale)))),
                Image.Resampling.BILINEAR,
            )
        arr = np.asarray(rgb)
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
    def _is_official_url(url: str) -> bool:
        return is_official_url(url)

    @staticmethod
    def analyze_text_indicators(text: str) -> dict:
        """Analyze extracted or raw text with adversarial normalization, intent-pair rules & unified URL forensics."""
        url_ready_text = normalize_url_source_text(text)
        normalized = normalize_scam_text(text)

        urls = extract_urls(url_ready_text)
        phones = sorted(set(TW_PHONE_PATTERN.findall(url_ready_text)) | set(TW_PHONE_PATTERN.findall(normalized)))
        accounts = sorted(set(BANK_ACCOUNT_PATTERN.findall(normalized)))

        matched_categories: list[dict] = []
        seen_cats: set[str] = set()
        raw_score = 0.0

        for rule_id, cat_id, label_zh, weight, pat_a, pat_b in INTENT_PAIR_RULES:
            m_a = pat_a.search(normalized)
            if not m_a:
                continue
            if pat_b is not None:
                m_b = pat_b.search(normalized)
                if not m_b:
                    continue
                hits = [m_a.group(0), m_b.group(0)]
            else:
                hits = [m_a.group(0)]

            raw_score += weight if cat_id not in seen_cats else weight * 0.45
            seen_cats.add(cat_id)
            matched_categories.append(
                {
                    "rule_id": rule_id,
                    "category_id": cat_id,
                    "label_zh": label_zh,
                    "matched_keywords": hits,
                    "contribution": weight,
                }
            )

        # Unified URL forensics (handles `@` spoofing, arbitrary TLDs, typo-squatting & brand tokens)
        url_report = inspect_urls_tool(urls) if urls else {"findings": [], "max_url_risk_100": 0.0}
        suspicious_urls: list[dict] = []
        has_only_official_urls = bool(urls) and all(is_official_url(u) for u in urls)

        for finding in url_report["findings"]:
            if finding["is_official_tw_domain"]:
                continue
            u_risk = float(finding["risk_score"])
            if u_risk >= 25.0:
                raw_score += min(58.0, max(22.0, u_risk * 0.68))
                suspicious_urls.append({"url": finding["url"], "reasons": finding["flags"]})

        if accounts and matched_categories:
            raw_score += 14.0

        # Context Disambiguation: Legitimate anti-fraud / bank / court / 165 educational notices
        advisory_match = ANTI_FRAUD_ADVISORY_RE.search(normalized)
        is_educational_advisory = False
        if advisory_match and not suspicious_urls and not accounts:
            # Disqualify only if message contains a direct coercive command not preceded by negation
            if not re.search(r"(馬上匯款|立刻轉帳|行員問就說|櫃檯問就說|把錢移到)", normalized):
                is_educational_advisory = True
                raw_score *= 0.18

        # Official domain trust damping when all links are verified official (.gov.tw / bank) and no mule account exists
        if has_only_official_urls and not accounts and not suspicious_urls:
            if is_educational_advisory or raw_score < 60:
                raw_score *= 0.35

        risk_score = min(100.0, round(raw_score, 1))
        risk_level = score_100_to_risk_level(risk_score)

        return {
            "text_risk_score_100": risk_score,
            "risk_level": risk_level,
            "normalized_preview": normalized[:160],
            "is_educational_advisory": is_educational_advisory,
            "matched_categories": matched_categories,
            "urls": urls,
            "suspicious_urls": suspicious_urls,
            "phone_numbers": phones,
            "possible_bank_accounts": accounts,
        }

    def analyze_text(self, text: str) -> dict:
        """Keyword rules first; the meaning model then lifts reworded scams to MEDIUM at most."""
        result = self.analyze_text_indicators(text)
        trusted = result["is_educational_advisory"] or (
            bool(result["urls"]) and all(is_official_url(u) for u in result["urls"])
        )
        suspicious = not trusted and any(self.semantic.is_suspicious(part) for part in _message_parts(text))
        result["semantic_suspicious"] = suspicious
        if suspicious and result["text_risk_score_100"] < SEMANTIC_ONLY_SCORE:
            result["text_risk_score_100"] = SEMANTIC_ONLY_SCORE
            result["risk_level"] = score_100_to_risk_level(SEMANTIC_ONLY_SCORE)
        return result

    def analyze_screenshot(self, image: Image.Image) -> dict:
        lines, full_text, ocr_ms = self.extract_text(image)
        indicators = self.analyze_text(full_text)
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
