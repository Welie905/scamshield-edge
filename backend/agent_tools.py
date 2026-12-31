"""Specialized offline investigation tools callable by the ScamShield Policy-Driven Verification Orchestrator.

Tools implemented:
1. Domain & URL Forensic Inspector — re-exported from unified `backend.url_forensics` (Single Source of Truth).
2. Taiwan 165 Anti-Fraud Playbook Matcher (maps multi-modal signals to the Top 6 Taiwan scam
   archetypes, identifies current attack stage, and predicts the scammer's next move).
"""

from __future__ import annotations

from backend.url_forensics import (
    DISTINCTIVE_BRAND_KEYWORDS,
    HIGH_RISK_TLDS,
    OFFICIAL_WHITELIST_SUFFIXES,
    PROTECTED_TW_BRANDS,
    SHORTENER_DOMAINS,
    extract_urls,
    inspect_urls_tool,
    is_official_url,
)

# Backward-compatible aliases
SHORTENERS = SHORTENER_DOMAINS
BRAND_KEYWORDS_SPOOF = list(DISTINCTIVE_BRAND_KEYWORDS)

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
        "attack_stage_zh": "冒充檢察官／警員以『涉案洗錢、非法金流、偵查不公開』製造恐慌，甚至搭配 AI 換臉視訊做假筆錄",
        "predicted_next_move_zh": "對方會要求你『不要告訴家人』，並指示把存款轉入所謂的『安全監管帳戶／指定帳號』或面交提款卡與密碼。",
        "defense_steps_zh": [
            "立刻掛斷電話或視訊！台灣檢警絕不會用視訊做筆錄，更沒有『監管帳戶』或要求轉錢至指定帳號。",
            "不要回撥對方給的號碼，請直接自行撥打 165 或 110，或向家人求證。",
            "切勿依指示前往銀行解除定存或對行員隱瞞用途（行員關懷提問是在救你的錢）。",
        ],
    },
    {
        "playbook_id": "TW165-KIN-03",
        "name_zh": "AI 換臉／AI 變聲「猜猜我是誰」假親友急難詐騙",
        "trigger_categories": {"urgency_and_secrecy"},
        "requires_media_fake": True,
        "attack_stage_zh": "利用 AI 深度偽造技術模仿親友聲音或臉孔，謊稱車禍、被扣留或急需週轉金",
        "predicted_next_move_zh": "對方會刻意壓短通話時間（避免 AI 露餡）並催促你立刻匯款到『朋友的代收帳戶』。",
        "defense_steps_zh": [
            "立刻掛斷目前的視訊或語音通話，改撥你手機裡『原本就存好的親友號碼』反查確認。",
            "若仍在視訊中，請對方『側臉揮手遮住鼻子』或問一個只有家人知道的私密暗號（AI 換臉常在此露餡）。",
            "在未親自聯繫到本人前，絕對不要進行任何轉帳或購買遊戲點數。",
        ],
    },
    {
        "playbook_id": "TW165-ATM-04",
        "name_zh": "假客服／解除分期付款與遠端操控詐騙",
        "trigger_categories": {"atm_installment_fraud"},
        "supports_deepfake_audio": True,
        "attack_stage_zh": "佯稱網購誤設批發商、賣場凍結或重複扣款，誘導操作 ATM、網銀或開啟螢幕分享",
        "predicted_next_move_zh": "假冒銀行專員打來，騙你輸入『解除代碼』（實際上是轉帳金額或帳號）並索取簡訊 OTP 驗證碼。",
        "defense_steps_zh": [
            "ATM 與網路銀行只有『轉出資金』的功能，絕對沒有『解除分期付款』或『身分驗證』功能。",
            "立刻掛斷並關閉螢幕分享，直接透過原本購物平台 App 內的官方客服管道查詢訂單。",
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
            "切勿點擊簡訊內的可疑短網址、含 `@` 偽裝連結或非 `.gov.tw` 結尾的政府網站連結。",
            "查詢罰單、水電費或補助請自行打開官方 App（如監理服務網、台水/台電官網）核對。",
            "若已不小心輸入卡號，請立刻致電發卡銀行客服辦理停卡止付。",
        ],
    },
    {
        "playbook_id": "TW165-SYN-06",
        "name_zh": "疑似 AI 生成／深度偽造影音素材預警",
        "trigger_categories": set(),
        "requires_media_fake": True,
        "attack_stage_zh": "偵測到影像或語音呈現 AI 合成／換臉異常特徵，可能用於假交友、假名人代言或假親友通話",
        "predicted_next_move_zh": "詐騙方常以合成影音建立信任或製造緊迫感，接著導入投資理財或急難借錢話術。",
        "defense_steps_zh": [
            "對該帳號或通話對象保持警戒，切勿僅憑頭像、單段語音或視訊畫面而輕信對方身分。",
            "若為親友語音，通訊軟體壓縮亦可能造成聲紋失真，建議直接回撥原有電話號碼二次確認。",
            "如對方開始談及投資獲利、加密貨幣或急用匯款，請立即封鎖並通報 165。",
        ],
    },
]


# Used when something looks wrong but no known script matched, so the advice never contradicts the warning.
UNCONFIRMED_PLAYBOOK = {
    "matched": False,
    "playbook_id": "UNCONFIRMED",
    "name_zh": "可疑，但還無法確定是哪一種手法",
    "attack_stage_zh": "內容有可疑的地方，但不符合已知的固定手法，需要你再查證。",
    "predicted_next_move_zh": "對方接下來若催你付款、要驗證碼、要你保密或安裝軟體，就很可能是詐騙。",
    "defense_steps_zh": [
        "先不要付款、不要提供驗證碼或證件，也不要點對方給的連結。",
        "用你原本就有的電話或官方網站聯絡對方，不要用訊息裡提供的號碼。",
        "拿不定主意就撥 165 詢問，或先和家人討論。",
    ],
}


def match_165_playbook_tool(
    matched_categories: list[str],
    vision_risk: float,
    audio_risk: float,
    url_risk: float,
) -> dict:
    """Match multimodal evidence against Taiwan 165 Anti-Fraud Playbook Knowledge Base."""
    cat_set = set(matched_categories)
    # Require stronger threshold for standalone audio (65+) vs vision (50+) to prevent voice false alarms
    media_fake = (vision_risk >= 50.0) or (audio_risk >= 65.0)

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
        if pb.get("supports_deepfake_audio") and audio_risk >= 55.0:
            score += 20
        if pb["playbook_id"] == "TW165-PHI-05" and url_risk >= 35.0:
            score += 38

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
