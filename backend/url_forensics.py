"""Unified URL extraction and offline domain phishing forensics (Single Source of Truth).

Shared by `backend.ocr_engine` and `backend.agent_tools` to prevent whitelist/TLD drift and catch:
1. `@` credential-spoofing authority attacks (`https://cathaybk.com.tw@evil.com/x`)
2. Arbitrary TLDs (`.info`, `.biz`, `.ru`, `.cn`, `.co`, `.cfd`, `.sbs`, `.top`, `.xyz`, etc.)
3. Brand typo-squatting without false-positiving legitimate domains (`linebank.com.tw`, `esunbank.com`,
   `sketchup.com`, `post.ch`, `github.com`).
"""

from __future__ import annotations

import math
import re
from urllib.parse import urlsplit

from backend.text_normalizer import normalize_url_source_text

# Legitimate high-value Taiwan institutions & major platforms (Single Source of Truth)
PROTECTED_TW_BRANDS: dict[str, list[str]] = {
    "政府與教育機關": [
        "gov.tw", "edu.tw", "npa.gov.tw", "165.npa.gov.tw", "mof.gov.tw",
        "etax.nat.gov.tw", "nat.gov.tw", "post.gov.tw", "mvdis.gov.tw",
        "nhi.gov.tw", "mohw.gov.tw", "mol.gov.tw", "moea.gov.tw", "water.gov.tw",
    ],
    "台灣主要銀行與支付": [
        "cathaybk.com.tw", "cathayholdings.com", "ctbcbank.com", "esunbank.com.tw",
        "esunbank.com", "fubon.com", "fubon.com.tw", "taishinbank.com.tw", "richart.tw",
        "bot.com.tw", "megabank.com.tw", "firstbank.com.tw", "linebank.com.tw",
        "sinopac.com", "hncb.com.tw", "changhwabank.com", "tcb-bank.com.tw",
        "landbank.com.tw", "yuanta.com.tw", "kgi.com.tw", "jkopay.com", "ipass.com.tw",
        "twse.com.tw",
    ],
    "通訊、電商與交通平台": [
        "line.me", "shopee.tw", "momoshop.com.tw", "pchome.com.tw", "books.com.tw",
        "eslite.com", "7-11.com.tw", "famiport.com.tw", "thsrc.com.tw",
        "facebook.com", "instagram.com", "google.com", "youtube.com",
        "apple.com", "microsoft.com", "github.com", "huggingface.co",
    ],
    "電信、物流與公用事業": [
        "cht.com.tw", "taiwanmobile.com", "fetnet.net", "taipower.com.tw",
        "fetc.net.tw", "t-cat.com.tw",
    ],
}

OFFICIAL_WHITELIST_SUFFIXES: tuple[str, ...] = tuple(
    sorted({d for group in PROTECTED_TW_BRANDS.values() for d in group})
)

HIGH_RISK_TLDS: set[str] = {
    ".xyz", ".top", ".vip", ".club", ".click", ".link", ".cc", ".shop", ".site",
    ".online", ".icu", ".buzz", ".work", ".live", ".loan", ".win", ".gq", ".tk",
    ".ml", ".cf", ".ga", ".cfd", ".sbs", ".cyou", ".pw", ".rest", ".fit", ".fun",
}

SHORTENER_DOMAINS: set[str] = {
    "bit.ly", "tinyurl.com", "reurl.cc", "pse.is", "lihi.io", "lihi1.com", "lihi2.com",
    "lihi.cc", "t.co", "goo.gl", "cutt.ly", "rb.gy", "is.gd", "shorturl.at",
}

# Distinctive brand stems safe for substring matching on non-whitelisted domains
DISTINCTIVE_BRAND_KEYWORDS: tuple[str, ...] = (
    "cathay", "ctbc", "esun", "fubon", "taishin", "sinopac", "megabank", "firstbank",
    "linebank", "richart", "shopee", "sh0pee", "momoshop", "pchome", "myship",
    "carousell", "taipower", "mvdis", "etax", "fetc", "twstock", "taiwanmobile",
)

# Short/ambiguous tokens matched ONLY on hyphen/dot word boundaries (never inside "sketchup" or "online")
TOKEN_BRAND_KEYWORDS: set[str] = {
    "gov", "post", "line", "etc", "etag", "nhi", "165", "momo", "cht", "twm", "fetnet", "mof", "mol", "npa",
}
# Subset of token keywords that are common global English words and require compound phishing tokens or risky TLD
GENERIC_GLOBAL_TOKENS: set[str] = {"post", "gov", "line", "etc"}

# Common phishing lure tokens hyphenated onto spoofed brand names (e.g. cathay-secure.info, esun-verify.ru)
PHISHING_LURE_HOST_TOKENS: set[str] = {
    "secure", "security", "verify", "login", "auth", "pay", "bill", "check",
    "update", "vip", "claim", "apply", "subsidy", "help", "renew", "unlock", "cancel", "track",
}

# File extensions excluded when matching bare `word.ext` without `http://` or `/path`
_NON_DOMAIN_EXTENSIONS: set[str] = {
    "jpg", "jpeg", "png", "gif", "webp", "bmp", "svg", "ico",
    "mp3", "wav", "m4a", "aac", "ogg", "flac", "mp4", "webm", "mov", "avi",
    "pdf", "doc", "docx", "xls", "xlsx", "csv", "txt", "md", "json", "py", "js", "html", "css",
    "exe", "bat", "zip", "rar", "7z", "onnx", "dll",
}

_SCHEME_URL_RE = re.compile(
    r"https?://[^\s\u4e00-\u9fff，。！？；：「」【】（）\"'<>]+",
    re.IGNORECASE,
)
_BARE_DOMAIN_RE = re.compile(
    r"(?<![A-Za-z0-9@_/])"
    r"(?:(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+(?:[a-zA-Z]{2,16}|xn--[a-zA-Z0-9]+)"
    r"|\d{1,3}(?:\.\d{1,3}){3})"
    r"(?::\d{2,5})?"
    r"(?:/[^\s\u4e00-\u9fff，。！？；：「」【】（）\"'<>]*)?",
    re.IGNORECASE,
)
IP_HOST_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")


def _clean_trailing_punct(u: str) -> str:
    return u.rstrip(".,;:!?)]}'\"")


def extract_urls(text: str) -> list[str]:
    """Extract full URLs (preserving `user@host` spoofing) and bare domains across any TLD."""
    cleaned = normalize_url_source_text(text)
    if not cleaned:
        return []

    found: list[str] = []
    occupied_spans: list[tuple[int, int]] = []

    for m in _SCHEME_URL_RE.finditer(cleaned):
        u = _clean_trailing_punct(m.group(0))
        if u:
            found.append(u)
            occupied_spans.append((m.start(), m.end()))

    for m in _BARE_DOMAIN_RE.finditer(cleaned):
        s, e = m.span()
        if any(not (e <= os_s or s >= os_e) for os_s, os_e in occupied_spans):
            continue
        u = _clean_trailing_punct(m.group(0))
        if not u:
            continue
        has_path = "/" in u
        host_part = u.split("/")[0].split(":")[0].lower()
        if IP_HOST_RE.match(host_part):
            if not has_path:
                continue
        else:
            tld = host_part.rsplit(".", 1)[-1]
            if not has_path and tld in _NON_DOMAIN_EXTENSIONS:
                continue
        found.append(u)

    return sorted(set(found))


def _parse_url_parts(raw_url: str) -> tuple[str, str, bool, str]:
    """Return `(normalized_url, host, has_at_spoof, fake_user_prefix)`."""
    norm = raw_url if re.match(r"^https?://", raw_url, re.IGNORECASE) else f"http://{raw_url}"
    parsed = urlsplit(norm)
    netloc = parsed.netloc or ""
    has_at = "@" in netloc
    fake_prefix = netloc.rsplit("@", 1)[0] if has_at else ""
    host = (parsed.hostname or "").lower().strip(".")
    return norm, host, has_at, fake_prefix


def is_official_url(raw_url: str) -> bool:
    """True ONLY if the actual destination host is an official domain AND no `@` userinfo spoofing exists."""
    _, host, has_at, _ = _parse_url_parts(raw_url)
    if not host or has_at:
        return False
    return any(host == suf or host.endswith("." + suf) for suf in OFFICIAL_WHITELIST_SUFFIXES)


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


def _extract_registrable_label(host: str) -> str:
    """Extract primary domain label (e.g. 'www.cathay-sec.com.tw' -> 'cathay-sec', 'post.ch' -> 'post')."""
    parts = [p for p in host.split(".") if p and p != "www"]
    if len(parts) >= 3 and parts[-2] in {"com", "gov", "org", "edu", "net", "co", "ac"} and len(parts[-1]) == 2:
        return parts[-3]
    if len(parts) >= 2:
        return parts[-2]
    return parts[0] if parts else host


def inspect_urls_tool(urls: list[str]) -> dict:
    """Deep offline forensic inspection of extracted URLs/domains."""
    findings: list[dict] = []
    max_risk = 0.0

    for raw_url in urls:
        _, host, has_at_spoof, fake_prefix = _parse_url_parts(raw_url)
        if not host:
            continue

        # 1. Official whitelist check (never matches if `@` spoofing is present!)
        if not has_at_spoof and is_official_url(raw_url):
            findings.append(
                {
                    "url": raw_url,
                    "host": host,
                    "risk_score": 0.0,
                    "is_official_tw_domain": True,
                    "flags": ["屬於已驗證之官方／知名正版網域"],
                }
            )
            continue

        risk = 0.0
        flags: list[str] = []

        # 2. `@` authority credential spoofing (e.g. https://cathaybk.com.tw@evil.com/x)
        if has_at_spoof:
            risk += 68.0
            flags.append(
                f"網址包含 '@' 帳號偽裝字元（表面偽裝為 '{fake_prefix}'，實際跳轉至 '{host}'），屬高危釣魚網址"
            )

        # 3. Unencrypted HTTP
        if raw_url.lower().startswith("http://"):
            risk += 18.0
            flags.append("使用未加密 HTTP 協定（正規金融／政府網站均為 HTTPS）")

        # 4. Raw IP address
        if IP_HOST_RE.match(host):
            risk += 45.0
            flags.append("直接使用 IP 位址而非正式網域（高度疑似釣魚站）")

        # 5. Punycode / IDN Homograph attack
        if "xn--" in host:
            risk += 40.0
            flags.append("包含 Punycode 國際化字元（疑似同形字偽裝攻擊）")

        # 6. URL Shortener hiding destination
        if any(host == sd or host.endswith("." + sd) for sd in SHORTENER_DOMAINS):
            risk += 30.0
            flags.append("使用短網址服務隱藏真實跳轉目的地")

        # 7. High-risk TLD
        has_risky_tld = False
        for tld in HIGH_RISK_TLDS:
            if host.endswith(tld):
                has_risky_tld = True
                risk += 32.0
                flags.append(f"使用詐騙高風險非常用頂級網域 ({tld})")
                break

        # 8. Brand impersonation / keyword spoofing (token-safe, zero false alarm on sketchup.com / post.ch)
        reg_label = _extract_registrable_label(host)
        host_no_tld = host.rsplit(".", 1)[0] if "." in host else host
        tokens = [t for t in re.split(r"[-.]", host_no_tld) if t and t != "www"]
        token_set = set(tokens)

        spoofed_hits: list[str] = [kw for kw in DISTINCTIVE_BRAND_KEYWORDS if kw in host_no_tld]
        for tk in TOKEN_BRAND_KEYWORDS & token_set:
            if tk in GENERIC_GLOBAL_TOKENS:
                if len(tokens) >= 2 or has_risky_tld or has_at_spoof:
                    spoofed_hits.append(tk)
            else:
                spoofed_hits.append(tk)

        if spoofed_hits:
            risk += 34.0
            uniq_hits = list(dict.fromkeys(spoofed_hits))
            flags.append(f"非官方網域卻夾帶機構／品牌關鍵字 ({', '.join(uniq_hits[:3])})，高度疑似仿冒站")
            lure_hits = sorted(token_set & PHISHING_LURE_HOST_TOKENS)
            if lure_hits:
                risk += 24.0
                flags.append(f"偽冒品牌網域結合釣魚誘導字詞 ({', '.join(lure_hits[:2])})")

        # 9. Typo-squatting Levenshtein check against protected Taiwan domains
        typo_matched = False
        for domains in PROTECTED_TW_BRANDS.values():
            for d in domains:
                d_base = _extract_registrable_label(d)
                if len(d_base) >= 5 and reg_label != d_base and abs(len(reg_label) - len(d_base)) <= 2:
                    if _levenshtein(reg_label, d_base) <= 2:
                        risk += 38.0
                        flags.append(f"網域名稱 '{reg_label}' 與正版 '{d}' 極度相似（疑似拼寫仿冒 Typo-squatting）")
                        typo_matched = True
                        break
            if typo_matched:
                break

        # 10. Abnormal randomness (DGA / disposable phishing domain)
        ent = _shannon_entropy(reg_label)
        if len(reg_label) >= 12 and ent >= 3.6:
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
