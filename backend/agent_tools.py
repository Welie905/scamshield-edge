"""Specialized offline investigation tools callable by the ScamShield Agentic AI Orchestrator.

Tools implemented:
1. Domain & URL Forensic Inspector (brand-impersonation typo-squatting, homograph/punycode,
   suspicious TLDs, URL shorteners, IP-literal links, Shannon entropy).
2. Taiwan 165 Anti-Fraud Playbook Matcher (maps multi-modal signals to the Top 6 Taiwan scam
   archetypes, identifies current attack stage, and predicts the scammer's next move).
3. Cross-Modal Forensic Consistency Checker (evaluates model disagreement & multi-signal synergy).
"""

from __future__ import annotations

import math
import re
from urllib.parse import urlparse

# Legitimate high-value Taiwan brands/institutions frequently spoofed by phishing kits
PROTECTED_TW_BRANDS: dict[str, list[str]] = {
    "政府機關 (.gov.tw)": ["gov.tw", "npa.gov.tw", "mof.gov.tw", "etax.nat.gov.tw", "post.gov.tw", "mvdis.gov.tw"],
    "台灣主要銀行": ["cathaybk.com.tw", "ctbcbank.com", "esunbank.com.tw", "fubon.com", "taishinbank.com.tw", "bot.com.tw", "megabank.com.tw", "firstbank.com.tw"],
    "通訊與電商平台": ["line.me", "shopee.tw", "momoshop.com.tw", "pchome.com.tw", "facebook.com", "instagram.com"],
    "電信與水電公用事業": ["cht.com.tw", "taiwanmobile.com", "fetnet.net", "taipower.com.tw", "water.gov.tw", "fetc.net.tw"],
}

BRAND_KEYWORDS_SPOOF = [
    "gov", "etax", "mvdis", "post", "cathay", "ctbc", "esun", "fubon", "taishin",
    "line", "shopee", "momo", "pchome", "taipower", "fetc", "etc", "bank", "twstock", "165",
]

HIGH_RISK_TLDS = {
    ".xyz", ".top", ".vip", ".club", ".click", ".link", ".cc", ".shop", ".site",
    ".online", ".icu", ".buzz", ".work", ".live", ".loan", ".win", ".gq", ".tk",
}
SHORTENERS = {
    "bit.ly", "tinyurl.com", "reurl.cc", "pse.is", "lihi1.com", "lihi2.com",
    "lihi.cc", "t.co", "goo.gl", "cutt.ly", "rb.gy", "is.gd", "shorturl.at",
}

IP_HOST_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")


def _shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts: dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = float(len(s))
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        return _levenshtein(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def inspect_urls_tool(urls: list[str]) -> dict:
    """Deep offline forensic inspection of extracted URLs/domains."""
    findings: list[dict] = []
    max_risk = 0.0

    for raw_url in urls:
        normalized = raw_url if re.match(r"^https?://", raw_url, re.IGNORECASE) else f"http://{raw_url}"
        parsed = urlparse(normalized)
        host = (parsed.hostname or "").lower().strip(".")
        if not host:
            continue

        risk = 0.0
        flags: list[str] = []

        # 1. Exact official whitelist check
        is_official = False
        for group, domains in PROTECTED_TW_BRANDS.items():
            if any(host == d or host.endswith("." + d) for d in domains):
                is_official = True
                break

        if is_official:
            findings.append(
                {
                    "url": raw_url,
                    "host": host,
                    "risk_score": 0.0,
                    "is_official_tw_domain": True,
                    "flags": ["屬於已驗證之台灣官方／知名正版網域"],
                }
            )
            continue

        # 2. Unencrypted HTTP
        if raw_url.lower().startswith("http://"):
            risk += 18.0
            flags.append("使用未加密 HTTP 協定（正規金融／政府網站均為 HTTPS）")

        # 3. Raw IP address
        if IP_HOST_RE.match(host):
            risk += 45.0
            flags.append("直接使用 IP 位址而非正式網域（高度疑似釣魚站）")

        # 4. Punycode / IDN Homograph attack
        if "xn--" in host:
            risk += 40.0
            flags.append("包含 Punycode 國際化字元（疑似同形字偽裝攻擊）")

        # 5. Shortener hiding destination
        if any(host == sd or host.endswith("." + sd) for sd in SHORTENERS):
            risk += 30.0
            flags.append("使用短網址服務隱藏真實跳轉目的地")

        # 6. High-risk TLD
        for tld in HIGH_RISK_TLDS:
            if host.endswith(tld):
                risk += 32.0
                flags.append(f"使用詐騙高風險非常用頂級網域 ({tld})")
                break

        # 7. Brand impersonation / keyword spoofing on non-official domain
        sld = host.split(".")[0]
        spoofed_hits = [kw for kw in BRAND_KEYWORDS_SPOOF if kw in host]
        if spoofed_hits:
            risk += 30.0
            flags.append(f"非官方網域卻夾帶機構／品牌關鍵字 ({', '.join(spoofed_hits[:3])})，高度疑似仿冒站")

        # 8. Typo-squatting Levenshtein check against protected Taiwan domains
        for group, domains in PROTECTED_TW_BRANDS.items():
            for d in domains:
                d_base = d.split(".")[0]
                if len(d_base) >= 4 and sld != d_base and _levenshtein(sld, d_base) <= 2:
                    risk += 38.0
                    flags.append(f"網域名稱 '{sld}' 與正版 '{d}' 極度相似（疑似拼寫仿冒 Typo-squatting）")
                    break

        # 9. Abnormal randomness (DGA / disposable phishing domain)
        ent = _shannon_entropy(sld)
        if len(sld) >= 12 and ent >= 3.6:
            risk += 15.0
            flags.append(f"網域字元亂度異常偏高 (entropy={ent:.2f})，疑似免洗釣魚網址")

        risk = min(100.0, risk)
        max_risk = max(max_risk, risk)
        findings.append(
            {
                "url": raw_url,
                "host": host,
                "risk_score": round(risk, 1),
                "is_official_tw_domain": False,
                "flags": flags or ["未知外部網域，建議勿輸入帳密或個資"],
            }
        )

    return {
        "urls_inspected": len(findings),
        "max_url_risk_100": round(max_risk, 1),
        "findings": findings,
    }


# Top 6 Taiwan 165 Anti-Fraud Archetypes
TW_165_PLAYBOOKS: list[dict] = [
    {
        "playbook_id": "TW165-INV-01",
        "name_zh": "假投資／名師飆股帶單詐騙",
        "trigger_categories": {"fake_investment"},
        "supports_deepfake_vision": True,
        "attack_stage_zh": "誘導下載假投資 App／加入 VIP 群組，或以『補繳保證金／解凍費』阻擋出金",
        "predicted_next_move_zh": "對方接下來會製造『限時中籤／獲利翻倍』假象，要求你匯款到私人人頭戶或購買 USDT 轉入假錢包，最後直接封鎖消失。",
        "defense_steps_zh": [
            "絕對不要點擊群組提供的外部 App 下載連結或匯款至個人帳戶（合法券商不會用 LINE 私人收款）。",
            "若已投入資金且被要求『先繳保證金／稅金才能出金』，100% 是二次收割詐騙，立刻止損切勿再匯！",
            "保留對方 LINE 群組截圖、網址與匯款帳號，立即撥打 165 反詐騙專線查證並報案。",
        ],
    },
    {
        "playbook_id": "TW165-GOV-02",
        "name_zh": "假檢警／公務機關監管帳戶詐騙",
        "trigger_categories": {"impersonation_authority"},
        "supports_deepfake_vision": True,
        "supports_deepfake_audio": True,
        "attack_stage_zh": "冒充檢察官／警員以『涉案洗錢、偵查不公開』製造恐慌，甚至搭配 AI 換臉視訊做假筆錄",
        "predicted_next_move_zh": "對方會要求你『不要告訴家人』，並指示把存款轉入所謂的『安全監管帳戶』或面交提款卡與密碼。",
        "defense_steps_zh": [
            "立刻掛斷電話或視訊！台灣檢警絕不會用視訊做筆錄，更沒有『監管帳戶』或『安全帳戶』。",
            "不要回撥對方給的號碼，請直接自行撥打 165 或 110，或向家人求證。",
            "切勿依指示前往銀行解除定存或對行員隱瞞用途（行員關懷提問是在救你的錢）。",
        ],
    },
    {
        "playbook_id": "TW165-KIN-03",
        "name_zh": "AI 換臉／AI 變聲「猜猜我是誰」假親友急難詐騙",
        "trigger_categories": {"urgency_and_secrecy"},
        "requires_media_fake": True,
        "attack_stage_zh": "利用 AI 深度偽造技術模仿親友聲音或臉孔，謊稱車禍、被綁架或急需週轉金",
        "predicted_next_move_zh": "對方會刻意壓短通話時間（避免 AI 露餡）並催促你立刻匯款到『朋友的代收帳戶』。",
        "defense_steps_zh": [
            "立刻掛斷目前的視訊或語音通話，改撥你手機裡『原本就存好的親友號碼』反查確認。",
            "若仍在視訊中，請對方『側臉揮手遮住鼻子』或問一個只有家人知道的私密暗號（AI 換臉常在此露餡）。",
            "在未親自聯繫到本人前，絕對不要進行任何轉帳或購買遊戲點數。",
        ],
    },
    {
        "playbook_id": "TW165-ATM-04",
        "name_zh": "假客服／解除分期付款詐騙",
        "trigger_categories": {"atm_installment_fraud"},
        "supports_deepfake_audio": True,
        "attack_stage_zh": "佯稱網購誤設批發商或重複扣款，誘導操作 ATM 或網路銀行轉帳",
        "predicted_next_move_zh": "假冒銀行專員打來，騙你輸入『解除代碼』（實際上是轉帳金額或帳號）並索取簡訊 OTP 驗證碼。",
        "defense_steps_zh": [
            "ATM 與網路銀行只有『轉出資金』的功能，絕對沒有『解除分期付款』或『身分驗證』功能。",
            "立刻掛斷，直接透過原本購物平台 App 內的官方客服管道查詢訂單。",
            "絕對不要把手機收到的 6 位數簡訊 OTP 驗證碼唸給任何人聽。",
        ],
    },
    {
        "playbook_id": "TW165-PHI-05",
        "name_zh": "釣魚簡訊／假政府補助／假罰單與包裹連結",
        "trigger_categories": {"phishing_lure"},
        "attack_stage_zh": "發送偽冒水電、ETC、罰單或政府補助簡訊，誘導點擊仿冒網址輸入信用卡與網銀帳密",
        "predicted_next_move_zh": "一旦你在假網頁輸入卡號與 OTP 驗證碼，盜刷集團會在數分鐘內完成多筆海外高金額刷卡。",
        "defense_steps_zh": [
            "切勿點擊簡訊內的可疑短網址或非 `.gov.tw` 結尾的政府網站連結。",
            "查詢罰單、水電費或補助請自行打開官方 App（如監理服務網、台水/台電官網）核對。",
            "若已不小心輸入卡號，請立刻致電發卡銀行客服辦理停卡止付。",
        ],
    },
    {
        "playbook_id": "TW165-SYN-06",
        "name_zh": "高度疑似 AI 生成／深度偽造影音素材",
        "trigger_categories": set(),
        "requires_media_fake": True,
        "attack_stage_zh": "偵測到影像或語音具有明顯 AI 合成／換臉偽造痕跡，常用於假交友、假名人代言或假客服頭像",
        "predicted_next_move_zh": "詐騙方通常會用光鮮亮麗的 AI 假身分建立信任或情感連結，接著導入投資理財或急難借錢話術。",
        "defense_steps_zh": [
            "對該帳號或通話對象保持高度警戒，切勿因頭像或視訊畫面而輕信對方身分。",
            "切勿在未見面核實前提供個人證件照、私密照或進行金錢往來。",
            "如對方開始談及投資獲利、加密貨幣或急用匯款，請立即封鎖並通報 165。",
        ],
    },
]


def match_165_playbook_tool(
    matched_categories: list[str],
    vision_risk: float,
    audio_risk: float,
    url_risk: float,
) -> dict:
    """Match multimodal evidence against Taiwan 165 Anti-Fraud Playbook Knowledge Base."""
    cat_set = set(matched_categories)
    media_fake = max(vision_risk, audio_risk) >= 50.0

    best_pb = None
    best_score = -1

    for pb in TW_165_PLAYBOOKS:
        score = 0
        req_cats = pb.get("trigger_categories", set())
        overlap = len(cat_set & req_cats)
        if overlap > 0:
            score += overlap * 50
        if pb.get("requires_media_fake"):
            if media_fake:
                score += 40
            else:
                continue
        if pb.get("supports_deepfake_vision") and vision_risk >= 50.0:
            score += 25
        if pb.get("supports_deepfake_audio") and audio_risk >= 50.0:
            score += 25
        if pb["playbook_id"] == "TW165-PHI-05" and url_risk >= 35.0:
            score += 35

        if score > best_score and score > 0:
            best_score = score
            best_pb = pb

    if best_pb is None:
        return {
            "matched": False,
            "playbook_id": "NONE",
            "name_zh": "未命中已知高風險詐騙劇本",
            "attack_stage_zh": "目前未觀察到明顯詐騙特徵",
            "predicted_next_move_zh": "無明顯異常；但涉及金錢轉帳仍請維持基本核實習慣。",
            "defense_steps_zh": [
                "目前系統未偵測到明顯偽造或詐騙話術特徵。",
                "若對方後續突然提出匯款、提供 OTP 驗證碼或安裝不明 App 等要求，請再次使用本系統檢測。",
            ],
        }

    return {
        "matched": True,
        "playbook_id": best_pb["playbook_id"],
        "name_zh": best_pb["name_zh"],
        "match_confidence": min(99, best_score),
        "attack_stage_zh": best_pb["attack_stage_zh"],
        "predicted_next_move_zh": best_pb["predicted_next_move_zh"],
        "defense_steps_zh": best_pb["defense_steps_zh"],
    }
