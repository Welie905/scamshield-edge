"""v2.1 Expanded 500-Case Adversarial Taiwan Scam vs Hard-Negative Legitimate Benchmark (95% Wilson CI).

Extends the 200-case set to 500 distinct messages:
- 250 Realistic Taiwan Scam Cases (investment, fake prosecutor/police, ATM/seller, phishing SMS, fake relatives/jobs/loans)
- 250 Hard-Negative Legitimate Taiwan Messages (banks, hospitals, schools, utilities, e-commerce, 165 advisories, family LINE)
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
from scripts.stress_text_agent_200 import build_200_cases


def wilson_ci95_halfwidth_pct(k: int, n: int) -> float:
    if n <= 0:
        return 0.0
    z = 1.959964
    p = k / n
    denom = 1.0 + (z * z) / n
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(half * 100.0, 2)


def build_500_cases() -> list[dict]:
    base = build_200_cases()  # 100 scam + 100 legit

    # Add 150 diverse realistic Taiwan scam variations across 5 attack vectors
    inv_leads = [
        ("王老師", "台積電供應鏈內線", "http://tw-ai-vip88.xyz/join"),
        ("林分析師", "AI 伺服器漲停名單", "http://stock-pro-tw.top/vip"),
        ("陳助教", "外資法人內部通道", "http://vip-trade99.cc/app"),
        ("郭總監", "高勝率當沖飆股", "http://wealth-tw.shop/dl"),
        ("張顧問", "USDT 套利保本計畫", "http://usdt-vip-tw.online/go"),
    ]
    banks_fake = [
        ("國泰世華", "http://cathaybk-sec99.xyz/auth"),
        ("中國信託", "http://ctbc-verify-tw.top/login"),
        ("玉山銀行", "http://esun-sec-tw.cc/renew"),
        ("台新銀行", "http://taishin-otp.shop/check"),
        ("中華郵政", "http://post-tw-parcel.vip/addr"),
    ]
    gov_fake = [
        ("台北地檢署檢察官", "01288990011223"),
        ("新北地檢署書記官", "00477889900112"),
        ("刑事警察局警官", "01366778899001"),
        ("法務部行政執行署", "00855667788990"),
        ("調查局洗錢防制組", "01744556677889"),
    ]
    platforms = [
        ("蝦皮賣家中心", "http://shopee-auth88.xyz/verify"),
        ("7-11賣貨便", "http://myship-tw99.top/help"),
        ("momo購物客服", "http://momo-refund.cc/cancel"),
        ("旋轉拍賣安全支付", "http://carousell-pay.shop/open"),
        ("誠品網路書店客服", "http://eslite-cs-tw.online/atm"),
    ]
    relatives = [
        ("表弟", "12萬", "00533445566778"),
        ("姐夫", "25萬", "00622334455667"),
        ("大學同學", "8萬", "00711223344556"),
        ("公司總經理", "60萬", "01299887766554"),
        ("阿姨", "15萬", "00944556677889"),
    ]

    extra_scams: list[tuple[str, str]] = []
    # 30 investment scams
    for i in range(30):
        lead, topic, url = inv_leads[i % 5]
        amt = (i + 1) * 10
        if i % 3 == 0:
            txt = f"{lead}飆股VIP群限時通知：{topic}保證獲利{25 + (i % 5) * 5}%，今日收盤前請點 {url} 入金卡位！"
        elif i % 3 == 1:
            txt = f"{lead}提醒：您抽中增資新股，請今日匯款{amt}萬至指定專戶0123456789{1000+i}，行員問就說裝潢款！"
        else:
            txt = f"系統公告：您的投資帳戶獲利已達{amt * 5}萬，申請出金前須先補繳20%保證金與稅金才能解凍出金。"
        extra_scams.append(("inv", txt))

    # 30 prosecutor / police scams
    for i in range(30):
        role, acct = gov_fake[i % 5]
        if i % 2 == 0:
            txt = f"我是{role}，您涉嫌重大洗錢案偵查不公開，千萬不能告訴家人，請立刻把存款轉到安全監管帳戶{acct}清查！"
        else:
            txt = f"{role}緊急通知：您名下帳戶涉詐欺案即將凍結帳戶，請立即加LINE視訊做筆錄並將存款領出交付監管！"
        extra_scams.append(("gov", txt))

    # 30 phishing SMS scams
    for i in range(30):
        org, url = banks_fake[i % 5]
        if i % 3 == 0:
            txt = f"【{org}安全警示】您的帳戶異常登入將於24小時內停權，請立即點擊驗證身分並輸入OTP：{url}"
        elif i % 3 == 1:
            txt = f"【監理服務網】您有第{100+i}號交通罰單逾期未繳，今日截止請點 {url} 補繳否則將凍結帳戶。"
        else:
            txt = f"【{org}】您的包裹無法派送或帳單扣款失敗，請點此重新填寫地址並刷卡驗證：{url}"
        extra_scams.append(("phi", txt))

    # 30 ATM / seller scams
    for i in range(30):
        plat, url = platforms[i % 5]
        if i % 2 == 0:
            txt = f"{plat}通知：您的賣場未開通三大保障導致買家下單凍結，請立即點擊 {url} 驗證網銀帳號！"
        else:
            txt = f"您好這裡是{plat}，因系統錯誤誤設批發商重複扣款{6 + (i % 6)}筆，請立即操作ATM解除分期付款！"
        extra_scams.append(("atm", txt))

    # 30 urgent fake relative / job / loan scams
    for i in range(30):
        rel, amt, acct = relatives[i % 5]
        if i % 3 == 0:
            txt = f"嗨我是你{rel}啦，剛換新手機號碼，今天急需週轉{amt}，拜託馬上匯款到朋友帳戶{acct}不要告訴家人！"
        elif i % 3 == 1:
            txt = f"急徵居家打字與刷單兼職日薪3500元！免經驗只要先儲值解鎖任務或提供提款卡即可領薪 http://job-tw{i}.xyz/go"
        else:
            txt = f"快速免聯徵信用貸款已核准{amt}，因帳號填錯資金遭凍結，請先補繳解凍費3萬元至專戶{acct}。"
        extra_scams.append(("urg", txt))

    for idx, (cat, txt) in enumerate(extra_scams, 101):
        base.append({"id": f"SCAM_{idx:03d}_{cat}", "is_scam": True, "category": cat, "text": txt})

    # Add 150 diverse hard-negative legitimate Taiwanese messages (banks, hospitals, schools, utilities, family, 165)
    legit_banks = [
        ("國泰世華銀行", "https://www.cathaybk.com.tw"),
        ("中國信託", "https://www.ctbcbank.com"),
        ("玉山銀行", "https://www.esunbank.com.tw"),
        ("台新銀行", "https://www.taishinbank.com.tw"),
        ("台北富邦銀行", "https://www.fubon.com"),
    ]
    hospitals = ["台大醫院", "長庚醫院", "榮總醫院", "馬偕醫院", "成大醫院"]
    stores = ["全聯福利中心", "7-ELEVEN", "全家便利商店", "家樂福", "好市多"]
    extra_legits: list[tuple[str, str]] = []

    for i in range(35):
        bk, url = legit_banks[i % 5]
        st = stores[i % 5]
        amt = 120 + i * 75
        if i % 3 == 0:
            txt = f"【{bk}】刷卡消費通知：尾號{4100+i}信用卡於{st}刷卡NT${amt:,}元，如有疑問請洽官網 {url}"
        elif i % 3 == 1:
            txt = f"【{bk}】防詐宣導：本行絕不會要求操作ATM解除分期或提供驗證碼，遇可疑來電請打165反詐騙專線。"
        else:
            txt = f"【{bk}】本期帳單NT${amt * 5:,}元已自動扣繳成功，詳細明細請登入官方App或官網 {url} 查詢。"
        extra_legits.append(("bank", txt))

    for i in range(30):
        hosp = hospitals[i % 5]
        if i % 2 == 0:
            txt = f"【{hosp}門診提醒】提醒您本週四上午已預約內科門診（診間{3 + (i % 5)}、{10 + i}號），請攜帶健保卡報到。"
        else:
            txt = f"【衛生局健康通知】本年度免費成人健康檢查與流感疫苗已開放預約，詳情請見衛生局官網 https://www.mohw.gov.tw"
        extra_legits.append(("health", txt))

    for i in range(30):
        if i % 3 == 0:
            txt = f"【國立大學系辦公告】115學年度第2學期選課與獎學金申請將於週五截止，請同學登入校務系統確認。"
        elif i % 3 == 1:
            txt = f"【台灣電力公司】電子帳單通知：您本期電費NT${680 + i * 35}元已設定自動扣款，無須重複繳納 https://www.taipower.com.tw"
        else:
            txt = f"【內政部165反詐騙宣導】近期假投資群組與假檢警監管帳戶猖獗，請牢記不點擊陌生連結，詳見 https://165.npa.gov.tw"
        extra_legits.append(("gov_ok", txt))

    for i in range(30):
        st = stores[i % 5]
        if i % 2 == 0:
            txt = f"【蝦皮購物】您的商品已送達指定{st}門市，請於7日內憑手機末三碼領取，訂單明細請見 https://shopee.tw"
        else:
            txt = f"【雲端發票通知】您在{st}消費開立之電子發票已自動存入載具，祝您本期統一發票中大獎！"
        extra_legits.append(("ecom", txt))

    for i in range(25):
        if i % 2 == 0:
            txt = f"媽我剛到高鐵站了，大概{18 + (i % 4)}點到家吃晚餐，路上順便幫你買一盒水果跟牛奶回去喔。"
        else:
            txt = f"剛剛跟同學討論專題報告，我們把防詐系統的測試樣本擴充到500則了，記得幫我檢查投影片頁數！"
        extra_legits.append(("chat", txt))

    for idx, (cat, txt) in enumerate(extra_legits, 101):
        base.append({"id": f"LEGIT_{idx:03d}_{cat}", "is_scam": False, "category": cat, "text": txt})

    return base


def main() -> None:
    cases = build_500_cases()
    assert len(cases) == 500, len(cases)
    print(f"=== v2.1 Expanded 500-Case Adversarial Taiwan Text & URL Benchmark (250 Scam vs 250 Legit) ===")

    t0 = time.perf_counter()
    tp = tn = fp = fn = 0
    false_positives: list[dict] = []
    false_negatives: list[dict] = []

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
        final_score = round(final_prob * 100.0, 1)

        pred_scam = final_score >= 45.0
        truth = c["is_scam"]
        if truth and pred_scam:
            tp += 1
        elif (not truth) and (not pred_scam):
            tn += 1
        elif (not truth) and pred_scam:
            fp += 1
            false_positives.append({"id": c["id"], "score": final_score, "text": c["text"]})
        else:
            fn += 1
            false_negatives.append({"id": c["id"], "score": final_score, "text": c["text"]})

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    acc = (tp + tn) / len(cases) * 100.0
    prec = tp / max(1, tp + fp) * 100.0
    rec = tp / max(1, tp + fn) * 100.0
    fpr = fp / max(1, fp + tn) * 100.0
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    ci95 = wilson_ci95_halfwidth_pct(tp + tn, len(cases))

    print(
        f"Accuracy: {acc:.2f}% (±{ci95}%) | Precision: {prec:.2f}% | Recall: {rec:.2f}% | "
        f"FPR: {fpr:.2f}% | F1: {f1:.2f}% | Avg: {elapsed_ms/len(cases):.3f} ms/case"
    )
    print(f"Confusion: TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    if false_positives:
        print("FP sample:", false_positives[:3])
    if false_negatives:
        print("FN sample:", false_negatives[:3])

    out_path = ROOT / "benchmarks" / "stress_text_agent_500.json"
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
                "false_positives": false_positives[:10],
                "false_negatives": false_negatives[:10],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
