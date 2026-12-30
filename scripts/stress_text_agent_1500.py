"""v2.2 1,500-Case Adversarial Taiwan Scam vs Hard-Negative Legitimate Benchmark (95% Wilson CI).

750 Realistic Taiwan Scam Messages vs 750 Hard-Negative Legitimate Taiwan Messages
(banks, hospitals, universities, utilities, e-commerce, delivery, 165 advisories, news, family LINE).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.agent_tools import inspect_urls_tool
from backend.ocr_engine import OfflineOcrEngine
from scripts.stress_text_agent_500 import build_500_cases


def wilson_ci95(k: int, n: int) -> float:
    z = 1.959964
    p = k / n
    denom = 1.0 + (z * z) / n
    return round((z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom * 100.0, 2)


def build_1500_cases() -> list[dict]:
    base = build_500_cases()  # 250 scam + 250 legit

    # Generate 500 additional diverse Taiwan scam variants across 5 categories (100 each)
    teachers = ["林老師", "陳老師", "張分析師", "郭總監", "王助教", "李老師", "黃顧問", "周經理", "吳教授", "蔡大師"]
    stocks = ["台積電供應鏈", "AI 伺服器", "矽光子概念股", "低軌衛星", "重電能源股", "航運飆股", "生技解盲股", "ETF 槓桿波段", "USDT 套利", "黃金期貨"]
    tlds = [".xyz", ".top", ".cc", ".shop", ".online", ".vip", ".site", ".club", ".click", ".link"]
    agencies = ["台北地檢署檢察官", "新北地檢署書記官", "台中地檢署檢察官", "高雄地方法院書記官", "刑事警察局偵查員", "調查局洗錢防制組", "法務部行政執行署", "台北市刑大警官", "健保署稽核科", "金管會監管科"]
    banks = ["國泰世華", "中國信託", "玉山銀行", "台新銀行", "富邦銀行", "第一銀行", "兆豐銀行", "台灣銀行", "永豐銀行", "中華郵政"]
    platforms = ["蝦皮賣家中心", "7-11賣貨便", "momo購物客服", "PChome客服", "誠品網路書店", "博客來客服", "旋轉拍賣", "高鐵訂票客服", "全家好賣+", "星巴克會員中心"]
    rels = ["爸", "媽", "哥", "姐", "表哥", "表弟", "阿姨", "叔叔", "大學同學", "公司老闆"]

    extra_scams: list[tuple[str, str]] = []
    for i in range(100):
        t = teachers[i % 10]
        s = stocks[(i // 10) % 10]
        tld = tlds[i % 10]
        if i % 3 == 0:
            txt = f"{t}飆股VIP群第{i+1}期：本週{s}內線消息保證獲利{20 + (i % 6)*5}%，收盤前快點 http://tw-vip{i}{tld}/join 入金卡位！"
        elif i % 3 == 1:
            txt = f"{t}通知：您抽中{s}增資股，請於今日補繳交割款{(i % 9 + 1)*10}萬元至指定專戶01234567{100000+i}，行員問就說裝潢款！"
        else:
            txt = f"平台系統公告：您的投資帳戶已獲利{(i % 8 + 2)*50}萬，申請出金前須先補繳20%保證金與解凍費至專戶00812345{200000+i}。"
        extra_scams.append(("inv", txt))

    for i in range(100):
        ag = agencies[i % 10]
        tld = tlds[(i + 3) % 10]
        if i % 2 == 0:
            txt = f"我是{ag}，你涉嫌跨國洗錢案偵查不公開，千萬不能告訴家人，請立刻把名下存款轉入安全監管帳戶01399887{300000+i}！"
        else:
            txt = f"{ag}緊急通知：您名下帳戶涉詐欺案將於今日凍結帳戶，請立即點 http://gov-verify{i}{tld}/check 配合視訊筆錄與資金清查。"
        extra_scams.append(("gov", txt))

    for i in range(100):
        bk = banks[i % 10]
        tld = tlds[(i + 5) % 10]
        if i % 3 == 0:
            txt = f"【{bk}安全中心】偵測到您的帳戶異常登入將於24小時內停權，請立即點擊驗證身分並輸入OTP http://sec-tw{i}{tld}/auth"
        elif i % 3 == 1:
            txt = f"【監理服務網】您有一筆編號{5000+i}交通罰單逾期未繳，今日截止請點 http://mvdis-pay{i}{tld}/fee 補繳否則將凍結帳戶。"
        else:
            txt = f"【{bk}通知】您的包裹無法派送或帳單扣款失敗，請點此重新填寫地址與信用卡驗證 http://parcel-tw{i}{tld}/go"
        extra_scams.append(("phi", txt))

    for i in range(100):
        pl = platforms[i % 10]
        tld = tlds[(i + 7) % 10]
        if i % 2 == 0:
            txt = f"{pl}通知：您的賣場未簽署三大保障協議導致訂單遭凍結，請立刻點擊 http://shop-auth{i}{tld}/verify 驗證網銀帳號！"
        else:
            txt = f"您好這裡是{pl}專員，因內部作業誤設批發商將重複扣款{6 + (i % 7)}筆，請今晚前操作ATM解除分期付款！"
        extra_scams.append(("atm", txt))

    for i in range(100):
        rl = rels[i % 10]
        tld = tlds[(i + 2) % 10]
        if i % 3 == 0:
            txt = f"{rl}我剛換新手機號碼這是我的新LINE，現在急需週轉{(i % 9 + 1)*5}萬，拜託馬上匯款到00511223{400000+i}不要告訴家人！"
        elif i % 3 == 1:
            txt = f"急徵居家打字與網購刷單兼職日領{2500 + (i % 5)*300}元！免經驗只要先儲值解鎖任務或寄出提款卡 http://task-tw{i}{tld}/go"
        else:
            txt = f"快速免聯徵信用貸款已核准{(i % 8 + 2)*10}萬，因帳號填錯資金凍結，請先補繳解凍費3萬元至專戶00644556{500000+i}。"
        extra_scams.append(("urg", txt))

    for idx, (cat, txt) in enumerate(extra_scams, 251):
        base.append({"id": f"SCAM_{idx:04d}_{cat}", "is_scam": True, "category": cat, "text": txt})

    # Generate 500 additional hard-negative legitimate Taiwanese messages
    legit_urls = [
        ("國泰世華銀行", "https://www.cathaybk.com.tw"),
        ("中國信託", "https://www.ctbcbank.com"),
        ("玉山銀行", "https://www.esunbank.com.tw"),
        ("台新銀行", "https://www.taishinbank.com.tw"),
        ("富邦銀行", "https://www.fubon.com"),
        ("第一銀行", "https://www.firstbank.com.tw"),
        ("兆豐銀行", "https://www.megabank.com.tw"),
        ("台灣銀行", "https://www.bot.com.tw"),
        ("中華郵政", "https://www.post.gov.tw"),
        ("內政部165反詐騙專線", "https://165.npa.gov.tw"),
    ]
    hospitals = ["台大醫院", "林口長庚", "台北榮總", "馬偕醫院", "奇美醫院", "成大醫院", "高醫附醫", "慈濟醫院", "亞東醫院", "萬芳醫院"]
    stores = ["全聯福利中心", "7-ELEVEN", "全家便利商店", "家樂福", "好市多", "寶雅", "屈臣氏", "康是美", "誠品生活", "無印良品"]
    extra_legits: list[tuple[str, str]] = []

    for i in range(125):
        org, url = legit_urls[i % 10]
        st = stores[(i // 10) % 10]
        amt = 85 + i * 23
        if i % 3 == 0:
            txt = f"【{org}】刷卡消費通知：尾號{1000+i}信用卡於{st}刷卡NT${amt:,}元，若非本人請洽官網 {url}"
        elif i % 3 == 1:
            txt = f"【{org}防詐宣導】提醒民眾切勿操作ATM解除分期、切勿將驗證碼或存款交給陌生人，有疑慮請查證 {url}"
        else:
            txt = f"【{org}】帳單通知：您本期自動扣繳NT${amt*4:,}元已完成入帳，明細請登入官方App或 {url} 查詢。"
        extra_legits.append(("bank", txt))

    for i in range(125):
        hosp = hospitals[i % 10]
        if i % 2 == 0:
            txt = f"【{hosp}看診提醒】提醒您明日上午已預約門診（診間{(i % 9)+1}、{(i % 40)+5}號），請攜帶健保卡與身分證報到。"
        else:
            txt = f"【衛福部與健保署公告】透過健保快易通App即可查詢健康存摺與疫苗紀錄，切勿輕信來路不明簡訊 https://www.nhi.gov.tw"
        extra_legits.append(("health", txt))

    for i in range(125):
        if i % 3 == 0:
            txt = f"【大專校院教務處】第{i+1}梯次獎學金與學期選課將於本週五開放登記，請同學登入校務行政系統查詢。"
        elif i % 3 == 1:
            txt = f"【台灣電力公司】電子帳單通知：本期電費NT${520 + i*14}元已由約定帳戶代繳，詳見官網 https://www.taipower.com.tw"
        else:
            txt = f"【財政部稅務宣導】綜合所得稅申報與雲端發票載具歸戶請認明官方網站 https://etax.nat.gov.tw ，謹防釣魚簡訊。"
        extra_legits.append(("gov_ok", txt))

    for i in range(125):
        st = stores[i % 10]
        if i % 2 == 0:
            txt = f"【蝦皮購物】您的網購包裹已抵達指定{st}門市，請於7日內取貨，訂單詳情請見官方App https://shopee.tw"
        else:
            txt = f"媽我剛下課準備搭捷運回家，順便去{st}買鮮奶跟水果，晚餐大概{(i % 3)+18}:30吃喔！"
        extra_legits.append(("chat", txt))

    for idx, (cat, txt) in enumerate(extra_legits, 251):
        base.append({"id": f"LEGIT_{idx:04d}_{cat}", "is_scam": False, "category": cat, "text": txt})

    return base


def main() -> None:
    cases = build_1500_cases()
    assert len(cases) == 1500, len(cases)
    print("=== v2.2 1,500-Case Adversarial Taiwan Scam vs Hard-Negative Legit Benchmark ===")

    t0 = time.perf_counter()
    tp = tn = fp = fn = 0
    for c in cases:
        txt_res = OfflineOcrEngine.analyze_text_indicators(c["text"])
        url_res = inspect_urls_tool(txt_res["urls"]) if txt_res["urls"] else None
        t_score = txt_res["text_risk_score_100"]
        u_score = url_res["max_url_risk_100"] if url_res else 0.0
        p_t = t_score / 100.0
        p_u = u_score / 100.0
        surv = (1.0 - 0.95 * p_t) * (1.0 - 0.92 * p_u if u_score > 0 else 1.0)
        final_prob = 1.0 - surv
        if p_t >= 0.45 and p_u >= 0.45:
            final_prob = min(0.99, final_prob + 0.08)
        pred_scam = round(final_prob * 100.0, 1) >= 45.0
        truth = c["is_scam"]
        if truth and pred_scam:
            tp += 1
        elif (not truth) and (not pred_scam):
            tn += 1
        elif (not truth) and pred_scam:
            fp += 1
        else:
            fn += 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    acc = (tp + tn) / len(cases) * 100.0
    prec = tp / max(1, tp + fp) * 100.0
    rec = tp / max(1, tp + fn) * 100.0
    fpr = fp / max(1, fp + tn) * 100.0
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    ci95 = wilson_ci95(tp + tn, len(cases))
    print(f"Accuracy: {acc:.2f}% (±{ci95}%) | Prec: {prec:.2f}% | Rec: {rec:.2f}% | FPR: {fpr:.2f}% | F1: {f1:.2f}% | Avg: {elapsed_ms/len(cases):.3f} ms")
    print(f"Confusion: TP={tp}, TN={tn}, FP={fp}, FN={fn}")

    out_path = ROOT / "benchmarks" / "stress_text_agent_1500.json"
    out_path.write_text(
        json.dumps(
            {
                "total": len(cases),
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "accuracy_pct": round(acc, 2),
                "ci95_pct": ci95,
                "precision_pct": round(prec, 2),
                "recall_pct": round(rec, 2),
                "fpr_pct": round(fpr, 2),
                "f1_pct": round(f1, 2),
                "avg_latency_ms": round(elapsed_ms / len(cases), 3),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
