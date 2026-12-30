"""Adversarial text normalization for Traditional/Simplified Chinese & obfuscated scam messages.

Defends against common rule-evasion tricks used by scammers:
1. Full-width ASCII characters (`ｈｔｔｐ`, `ＡＴＭ`, `０１２３`) via Unicode NFKC.
2. Zero-width & invisible characters (`\\u200b`, `\\u200c`, `\\ufeff`, soft hyphens, bidi overrides).
3. Simplified Chinese (`简体字`) & common character variants (`臺->台`, `賬/帐->帳`, `証/证->證`, `户->戶`).
4. Deliberate spaces or punctuation inserted between Chinese characters (`檢 察 官`, `監.管.帳.戶`)
   or inside fraud acronyms (`A T M`, `L I N E`, `O T P`, `U S D T`).
5. Defanged phishing URLs (`hxxp://mvdis-tw[.]top`).
"""

from __future__ import annotations

import re
import unicodedata

# Invisible / zero-width / formatting control characters
_INVISIBLE_RE = re.compile(r"[\u00ad\u034f\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")

# Defanged URL brackets often seen in SMS/chat tricks
_DEFANG_DOT_RE = re.compile(r"\[\s*\.\s*\]|\(\s*\.\s*\)|\{\s*\.\s*\}|\(\s*dot\s*\)", re.IGNORECASE)
_DEFANG_HTTP_RE = re.compile(r"\bhxxps?(?=://)", re.IGNORECASE)

# Spaced out Latin scam acronyms (e.g. "A T M", "L I N E", "O T P", "U S D T", "V I P", "A P P")
_SPACED_ACRONYMS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bA[\s.\-_]+T[\s.\-_]+M\b", re.IGNORECASE), "ATM"),
    (re.compile(r"\bL[\s.\-_]+I[\s.\-_]+N[\s.\-_]+E\b", re.IGNORECASE), "LINE"),
    (re.compile(r"\bO[\s.\-_]+T[\s.\-_]+P\b", re.IGNORECASE), "OTP"),
    (re.compile(r"\bU[\s.\-_]+S[\s.\-_]+D[\s.\-_]+T\b", re.IGNORECASE), "USDT"),
    (re.compile(r"\bV[\s.\-_]+I[\s.\-_]+P\b", re.IGNORECASE), "VIP"),
    (re.compile(r"\bA[\s.\-_]+P[\s.\-_]+P\b", re.IGNORECASE), "APP"),
    (re.compile(r"\bE[\s.\-_]+T[\s.\-_]+C\b", re.IGNORECASE), "ETC"),
]

# Inter-CJK adversarial spacing or obfuscation dots/hyphens (preserves newlines so line structure stays intact)
_INTER_CJK_NOISE_RE = re.compile(
    r"(?<=[\u4e00-\u9fff])[ \t\u3000·•・‧._\-*~|\\/]+(?=[\u4e00-\u9fff])"
)
# Also remove space between CJK and adjacent ASCII letters/digits (e.g., "加 LINE" -> "加LINE")
_CJK_ASCII_SPACE_RE = re.compile(
    r"(?<=[\u4e00-\u9fff])[ \t\u3000]+(?=[A-Za-z0-9])|(?<=[A-Za-z0-9])[ \t\u3000]+(?=[\u4e00-\u9fff])"
)

# Phrase-level Simplified -> Traditional replacements for context-dependent characters (系/裡/後/準)
_PHRASE_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("联系", "聯繫"),
    ("联络", "聯絡"),
    ("这里", "這裡"),
    ("這里", "這裡"),
    ("那里", "那裡"),
    ("家里", "家裡"),
    ("里面", "裡面"),
    ("后台", "後台"),
    ("最后", "最後"),
    ("之后", "之後"),
    ("以后", "以後"),
    ("背后", "背後"),
    ("核准", "核准"),
    ("标准", "標準"),
    ("准备", "準備"),
    ("精准", "精準"),
    ("帐户", "帳戶"),
    ("账户", "帳戶"),
    ("账号", "帳號"),
    ("帐号", "帳號"),
    ("转账", "轉帳"),
    ("转帐", "轉帳"),
    ("台湾", "台灣"),
    ("臺灣", "台灣"),
    ("臺北", "台北"),
    ("臺中", "台中"),
    ("臺南", "台南"),
    ("臺東", "台東"),
)

# Unambiguous 1-to-1 Simplified -> Traditional & Taiwan variant character table
_S2T_SRC = (
    "检钱请转账帐卢监警传羁侦开关冻结资产执书记证调卫税财务总经处违规罚单补贴节劳动医药"
    "诈骗录视讯话电门号办协议签认验证码银网风险紧通报联飙内线获领费额师团队专属买卖涨稳"
    "赚赔币矿质汇贷审缴纳约锁员级权点击链载软体脑机换亲爱车祸伤帮万亿块国际华东亚湾邮递"
    "顺丰猫虾诚铁订饭优惠奖礼积过时间钟岁儿妈爷婶叔们这为会对说问诉别绝无没从来进还发现"
    "实际样个条笔张辆双两几装业职佣评价薪酬垫货创店铺缉户臺賬証祕滙綫裏"
    "户购实认证码转帐账户资金冻结检察院公安厅派出所拘留逮捕通缉传唤涉案洗钱监管安全专户"
    "保证金解冻费手续费税款出金提现充值入金稳赚内幕老师带单涨停申购中签交割违约客服专员"
    "分期扣款取消订单异常升级批发商实名认证银行卡提款卡密码网银存折贷款免联征刷单兼职"
    "包裹快递无法派送逾期未缴停权锁定点击链接立即验证补贴津贴抽奖中奖亲属急用周转车祸"
    "医院手术保密隐瞒行员柜台装潢买车朋友代收"
)
_S2T_DST = (
    "檢錢請轉帳帳盧監警傳羈偵開關凍結資產執書記證調衛稅財務總經處違規罰單補貼節勞動醫藥"
    "詐騙錄視訊話電門號辦協議簽認驗證碼銀網風險緊通報聯飆內線獲領費額師團隊專屬買賣漲穩"
    "賺賠幣礦質匯貸審繳納約鎖員級權點擊鏈載軟體腦機換親愛車禍傷幫萬億塊國際華東亞灣郵遞"
    "順豐貓蝦誠鐵訂飯優惠獎禮積過時間鐘歲兒媽爺嬸叔們這為會對說問訴別絕無沒從來進還發現"
    "實際樣個條筆張輛雙兩幾裝業職傭評價薪酬墊貨創店鋪緝戶台帳證秘匯線裡"
    "戶購實認證碼轉帳帳戶資金凍結檢察院公安廳派出所拘留逮捕通緝傳喚涉案洗錢監管安全專戶"
    "保證金解凍費手續費稅款出金提現充值入金穩賺內幕老師帶單漲停申購中籤交割違約客服專員"
    "分期扣款取消訂單異常升級批發商實名認證銀行卡提款卡密碼網銀存摺貸款免聯徵刷單兼職"
    "包裹快遞無法派送逾期未繳停權鎖定點擊鏈接立即驗證補貼津貼抽獎中獎親屬急用週轉車禍"
    "醫院手術保密隱瞞行員櫃檯裝潢買車朋友代收"
)
assert len(_S2T_SRC) == len(_S2T_DST), f"S2T table length mismatch: {len(_S2T_SRC)} != {len(_S2T_DST)}"
_S2T_TRANSLATION = str.maketrans(_S2T_SRC, _S2T_DST)


def normalize_url_source_text(raw: str) -> str:
    """Light normalization that preserves URL tokens/boundaries while cleaning full-width & zero-width tricks."""
    if not raw:
        return ""
    s = unicodedata.normalize("NFKC", raw)
    s = _INVISIBLE_RE.sub("", s)
    s = _DEFANG_DOT_RE.sub(".", s)
    s = _DEFANG_HTTP_RE.sub(lambda m: "https" if m.group(0).lower().endswith("s") else "http", s)
    return s.strip()


def normalize_scam_text(raw: str) -> str:
    """Full adversarial normalization for scam intent & keyword analysis."""
    s = normalize_url_source_text(raw)
    if not s:
        return ""

    for src_p, dst_p in _PHRASE_REPLACEMENTS:
        if src_p in s:
            s = s.replace(src_p, dst_p)

    s = s.translate(_S2T_TRANSLATION)

    for pat, repl in _SPACED_ACRONYMS:
        s = pat.sub(repl, s)

    # Collapse repeated inter-CJK obfuscation noise (run twice for single-char alternating patterns)
    s = _INTER_CJK_NOISE_RE.sub("", s)
    s = _INTER_CJK_NOISE_RE.sub("", s)
    s = _CJK_ASCII_SPACE_RE.sub("", s)
    return s
