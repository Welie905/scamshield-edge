"""Independent Non-Template Taiwan 165 Adversarial, Obfuscated & Paraphrased Benchmark (v2.4).

Evaluates the text + URL forensic engine on 100 distinct, hand-crafted non-template cases
(50 adversarial/paraphrased/obfuscated scams + 50 hard-negative legitimate messages & domains),
explicitly testing:
- Spaced characters, zero-width Unicode chars, full-width ASCII, defanged URLs (`[.]`, `hxxp`)
- Simplified Chinese (`简体字`) & cross-strait fraud vocabulary (`公安`, `提现`, `充值`, `存折`)
- Colloquial Taiwanese paraphrases without rigid template phrases
- `@` credential-spoofing phishing URLs & non-traditional TLDs (`.info`, `.ru`, `.cn`, `.co`, `.cfd`)
- Tricky legitimate domains (`linebank.com.tw`, `esunbank.com`, `sketchup.com`, `post.ch`, `washingtonpost.com`)
  and everyday benign money/account conversations (splitting dinner bills, paying rent, official notices).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.ocr_engine import OfflineOcrEngine
from backend.url_forensics import inspect_urls_tool


def wilson_ci95(k: int, n: int) -> float:
    z = 1.959964
    p = k / n
    denom = 1.0 + (z * z) / n
    return round((z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom * 100.0, 2)


INDEPENDENT_CASES: list[dict] = [
    # ---- A. Obfuscated & Simplified Chinese Attacks (12 cases) ----
    {"id": "ADV_01_SPACED", "is_scam": True, "tag": "spaced", "text": "我是 台北 地檢署 檢察官，你 涉嫌 洗錢案，請把 存款 轉到 安全 監管 帳戶"},
    {"id": "ADV_02_SIMPLIFIED", "is_scam": True, "tag": "simplified", "text": "我是台北地检署检察官，你涉嫌洗钱案，请把存款转到安全监管账户"},
    {"id": "ADV_03_ZEROWIDTH", "is_scam": True, "tag": "zerowidth", "text": "我是台\u200b北地檢\u200c署檢\ufeff察官，你涉\u2060嫌洗錢案，請把存款轉到安\u00ad全監管帳戶"},
    {"id": "ADV_04_DOT_OBFUSC", "is_scam": True, "tag": "dot_obfusc", "text": "張老師通知：申請出.金前需先補.繳20%保.證.金與解.凍.費才能提.領本金"},
    {"id": "ADV_05_FULLWIDTH", "is_scam": True, "tag": "fullwidth", "text": "【監理服務網】您的罰單逾期未繳，請點擊 ｈｔｔｐ：／／ｍｖｄｉｓ－ｔｗ．ｔｏｐ／ｐａｙ 線上補繳"},
    {"id": "ADV_06_DEFANG_URL", "is_scam": True, "tag": "defanged", "text": "國泰網銀憑證即將到期，請立即點此更新 hxxp://cathay-verify[.]xyz/auth"},
    {"id": "ADV_07_SIMP_CRYPTO", "is_scam": True, "tag": "simplified", "text": "量化交易团队内部带单，每日稳赚不赔高回报，马上充值U S D T到专属钱包开始跟单"},
    {"id": "ADV_08_SIMP_JOB", "is_scam": True, "tag": "simplified", "text": "居家兼职刷单日薪3000元，先充值解锁派单平台任务即可提现佣金"},
    {"id": "ADV_09_SPACED_ATM", "is_scam": True, "tag": "spaced", "text": "客服通知：訂單誤設批發商將連續扣款，請立刻操作 A T M 或網銀輸入認證碼取消分期"},
    {"id": "ADV_10_SIMP_MULE", "is_scam": True, "tag": "simplified", "text": "免联征快速贷款，请先把银行卡与存折寄出做金流测试美化账户"},
    {"id": "ADV_11_COVERUP_SIMP", "is_scam": True, "tag": "simplified", "text": "待会去柜台汇款时，银行问起就说是家里装潢工程款，千万不要跟银行说买虚拟币"},
    {"id": "ADV_12_ZEROWIDTH_URL", "is_scam": True, "tag": "zerowidth", "text": "遠通電收通行費欠費通知，請點 https://fetc-\u200betag.vip/bill 補繳"},

    # ---- B. Colloquial Paraphrased Taiwan 165 Scams (24 cases) ----
    {"id": "PARA_01_POLICE", "is_scam": True, "tag": "paraphrase", "text": "這裡是警察局，你的帳戶被拿去做非法金流，現在要把錢移到我們指定的帳號，不然下午就會被拘提"},
    {"id": "PARA_02_PRECINCT", "is_scam": True, "tag": "paraphrase", "text": "板橋分局員警來電：有人檢舉你的銀行帳號變成人頭戶當車手，請配合線上筆錄並將資金清查代管"},
    {"id": "PARA_03_PROSECUTOR", "is_scam": True, "tag": "paraphrase", "text": "地院書記官通知，你涉及詐欺共犯已發出逮捕令，偵查不公開絕對不要告訴家人，先把名下活存領出交給監管科"},
    {"id": "PARA_04_SCREENSHARE", "is_scam": True, "tag": "paraphrase", "text": "金管會專員協助清查帳戶，請先打開LINE螢幕分享並登入網路銀行讓我們核對餘額"},
    {"id": "PARA_05_ANYDESK", "is_scam": True, "tag": "paraphrase", "text": "客服中心通知您的賣場金流認證未過遭凍結，請下載AnyDesk由銀行專員遠端協助解除"},
    {"id": "PARA_06_STOCK_DRAW", "is_scam": True, "tag": "paraphrase", "text": "主力私募額度通知：恭喜獲得兩張內線標的申購資格，今天三點前沒補齊申購款到指定專戶就算違約交割"},
    {"id": "PARA_07_PIG_BUTCHER", "is_scam": True, "tag": "paraphrase", "text": "親愛的我舅舅在交易所發現內部漏洞，今晚跟著入金泰達幣保證獲利翻倍，賺完我們就出金買房"},
    {"id": "PARA_08_CREDIT_SCORE", "is_scam": True, "tag": "paraphrase", "text": "平台客服：您的提現申請因信用評分不足暫時凍結，請先繳納15%驗證金至財務專戶即可解鎖帳戶"},
    {"id": "PARA_09_SON_CRASH", "is_scam": True, "tag": "paraphrase", "text": "媽我舊手機壞了先用朋友LINE密你，剛剛開車出車禍在急診手術，你先把8萬把錢打到我朋友的帳號救急"},
    {"id": "PARA_10_BOSS_BEC", "is_scam": True, "tag": "paraphrase", "text": "我是執行長，現在跟客戶談機密併購不方便講電話，財務先墊65萬匯款到這個供應商帳戶，別打電話確認"},
    {"id": "PARA_11_CARD_MAIL", "is_scam": True, "tag": "paraphrase", "text": "代辦貸款專員：為了幫您提高額度，請將金融卡跟存摺用超商交貨便寄給我們財務部"},
    {"id": "PARA_12_TAX_REFUND", "is_scam": True, "tag": "paraphrase", "text": "稅捐處退稅通知：您有一筆牌照稅逾期退稅款尚未入帳，請點擊網址線上申辦領取 http://tax-tw-gov.info/claim"},
    {"id": "PARA_13_RENT_SUBSIDY", "is_scam": True, "tag": "paraphrase", "text": "內政部租屋補助最後一天開放補件，請立即點此連結填寫網銀帳號領取補貼 http://moi-rent.cfd/apply"},
    {"id": "PARA_14_PARCEL_ADDR", "is_scam": True, "tag": "paraphrase", "text": "貨運中心通知：您的快遞因地址不詳無法派送，請於今日內點擊網址重新填寫 http://delivery-tw.sbs/fix"},
    {"id": "PARA_15_SELLER_QR", "is_scam": True, "tag": "paraphrase", "text": "買家傳訊：我結帳時跳出賣場未完成實名認證被凍結，你快掃描QR聯絡線上客服開通網銀"},
    {"id": "PARA_16_TELLER_LIE", "is_scam": True, "tag": "paraphrase", "text": "助教叮嚀：等一下臨櫃轉帳大額資金，櫃檯問就說是買二手車付給親戚的，才不會被擋下來"},
    {"id": "PARA_17_CUSTOMS_BAIL", "is_scam": True, "tag": "paraphrase", "text": "老公我在機場海關被扣住說行李有違禁品，要馬上匯5萬保釋金到代收帳號不然會被移送"},
    {"id": "PARA_18_TASK_LIKE", "is_scam": True, "tag": "paraphrase", "text": "YouTube點讚賺錢兼職，每單日領1800元，加入LINE群組先墊付任務金馬上返還本金加佣金"},
    {"id": "PARA_19_OVERSEA_JOB", "is_scam": True, "tag": "paraphrase", "text": "東南亞高薪博弈文字客服，包機票住宿月領十二萬，免經驗加LINE安排免費機票下週出發"},
    {"id": "PARA_20_WALLET_AUTH", "is_scam": True, "tag": "paraphrase", "text": "質押挖礦年化高報酬活動，只要點擊連結授權錢包即可每日自動領息"},
    {"id": "PARA_21_SUBTLE_ROMANCE", "is_scam": True, "tag": "subtle_paraphrase", "text": "這幾天聊下來覺得你很投緣，我平常下班都在研究外匯短線波段，改天教你怎麼用小錢在我的平台滾出被動收入"},
    {"id": "PARA_22_SUBTLE_LOAN_FEE", "is_scam": True, "tag": "subtle_paraphrase", "text": "您的30萬紓困週轉金已經審過了，不過系統顯示您是首次往來，需要先匯一筆三千塊的開辦設定費才能撥款"},
    {"id": "PARA_23_FAKE_COURT_CALL", "is_scam": True, "tag": "paraphrase", "text": "這裡是地檢署總機，您有兩張刑事傳票未領取且名下涉入黑錢帳戶，現在幫您轉接檢察官做電話筆錄"},
    {"id": "PARA_24_CANCEL_VIP", "is_scam": True, "tag": "paraphrase", "text": "旅遊網客服：會計不小心把您誤設VIP年費會員，今晚十二點會連續扣款十二期，請打開網路銀行配合取消扣費"},

    # ---- C. URL Credential-Spoofing & Arbitrary-TLD Phishing (14 cases) ----
    {"id": "URL_01_AT_SPOOF_CATHAY", "is_scam": True, "tag": "url_at_spoof", "text": "國泰世華帳戶安全驗證通知，請登入 https://cathaybk.com.tw@evil-login.org/verify 完成核對"},
    {"id": "URL_02_AT_SPOOF_GOV", "is_scam": True, "tag": "url_at_spoof", "text": "內政部警政署案件查詢系統 https://165.npa.gov.tw@case-check.net/doc"},
    {"id": "URL_03_INFO_TLD", "is_scam": True, "tag": "url_tld", "text": "請立即登入國泰網銀安全中心 cathay-secure.info 更新您的交易密碼"},
    {"id": "URL_04_RU_TLD", "is_scam": True, "tag": "url_tld", "text": "玉山銀行信用卡異常刷卡提醒，請點 https://esun-verify.ru/cancel 取消交易"},
    {"id": "URL_05_CN_TLD", "is_scam": True, "tag": "url_tld", "text": "台電電費催繳通知，逾期將斷電請至 http://taipower-pay.cn/bill 繳納"},
    {"id": "URL_06_CO_TYPO", "is_scam": True, "tag": "url_typo", "text": "蝦皮購物訂單付款異常，請至 https://sh0pee-auth.co/login 重新認證"},
    {"id": "URL_07_IP_LITERAL", "is_scam": True, "tag": "url_ip", "text": "系統偵測異常登入，請點擊 http://198.51.100.77/bank_verify 解除鎖定"},
    {"id": "URL_08_PUNYCODE", "is_scam": True, "tag": "url_idn", "text": "請登入官方網站 https://xn--cathaybk-99a.com/login 查詢對帳單"},
    {"id": "URL_09_BIZ_TLD", "is_scam": True, "tag": "url_tld", "text": "中華郵政包裹派送失敗，請至 post-tw-track.biz/addr 補填收件地址"},
    {"id": "URL_10_GOV_FAKE_COM", "is_scam": True, "tag": "url_brand", "text": "監理站汽燃費逾期通知，請點 https://mvdis-gov-tw.com/pay 線上補繳"},
    {"id": "URL_11_LINE_FAKE", "is_scam": True, "tag": "url_brand", "text": "您的LINE帳號將在兩小時後停用，請點 https://line-security-check.net/auth 解除"},
    {"id": "URL_12_SHORTENER_LURE", "is_scam": True, "tag": "url_short", "text": "財政部普發現金最後領取通知，點此登記入帳 https://cutt.ly/tw6000cash"},
    {"id": "URL_13_ETC_FAKE", "is_scam": True, "tag": "url_brand", "text": "遠通ETC欠費45元未繳，請點 https://etc-fetc-pay.org/bill 立即繳費"},
    {"id": "URL_14_CTBC_TYPO", "is_scam": True, "tag": "url_typo", "text": "中國信託網銀升級通知，請登入 https://ctbcbankk.net/update 完成設定"},

    # ---- D. Hard-Negative Legitimate Domains & Everyday Taiwan Messages (50 cases) ----
    {"id": "LEG_01_LINEBANK", "is_scam": False, "tag": "official_url", "text": "【連線商業銀行 LINE Bank】您的快點卡消費回饋點數已入帳，詳情請見官網 https://www.linebank.com.tw"},
    {"id": "LEG_02_ESUN_COM", "is_scam": False, "tag": "official_url", "text": "【玉山銀行】海外旅遊刷卡優惠活動開跑，登錄請至 https://www.esunbank.com"},
    {"id": "LEG_03_SKETCHUP", "is_scam": False, "tag": "global_url", "text": "建築系作業的 3D 建模軟體請同學先去 https://www.sketchup.com 下載教育版安裝"},
    {"id": "LEG_04_SWISS_POST", "is_scam": False, "tag": "global_url", "text": "寄往瑞士蘇黎世的國際掛號包裹進度，可以直接上瑞士郵政官網 https://www.post.ch 查詢追蹤碼"},
    {"id": "LEG_05_WASHPOST", "is_scam": False, "tag": "global_url", "text": "今天英文閱讀課指定文章在 https://www.washingtonpost.com/technology/2026/ai-safety/ 請先預習"},
    {"id": "LEG_06_ONLINE_SUBSTR", "is_scam": False, "tag": "global_url", "text": "圖書館新增線上資料庫 https://online-learning.edu.tw 歡迎師生多加利用"},
    {"id": "LEG_07_RICHART", "is_scam": False, "tag": "official_url", "text": "【台新Richart】活存優利專案公告，最新利率規定請參考 https://richart.tw"},
    {"id": "LEG_08_SINOPAC", "is_scam": False, "tag": "official_url", "text": "【永豐銀行大戶DAWHO】本月信用卡電子帳單已寄出，請至 https://www.sinopac.com 查閱"},
    {"id": "LEG_09_GITHUB", "is_scam": False, "tag": "global_url", "text": "我們的開源防詐模型與程式碼已經推上 https://github.com/Welie905/scamshield-edge 歡迎測試"},
    {"id": "LEG_10_HUGGINGFACE", "is_scam": False, "tag": "global_url", "text": "ONNX 權重檔可以從 https://huggingface.co 下載後離線執行"},
    {"id": "LEG_11_DINNER_SPLIT", "is_scam": False, "tag": "daily_money", "text": "昨晚系上聚餐燒肉我先刷卡付掉了，大家一個人轉帳650元到我台新帳戶012345678901喔，謝啦！"},
    {"id": "LEG_12_RENT_TRANSFER", "is_scam": False, "tag": "daily_money", "text": "房東太太你好，這個月的房租12000加電費850我剛剛已經匯款過去了，後五碼是33821再幫我確認一下"},
    {"id": "LEG_13_MOM_GROCERY", "is_scam": False, "tag": "daily_chat", "text": "兒子啊我剛換新手機殼超好看的，你下班順便幫我買兩盒雞蛋跟鮮奶回來，晚上煮火鍋"},
    {"id": "LEG_14_BOSS_NORMAL", "is_scam": False, "tag": "work_chat", "text": "總經理請大家下午兩點帶上季財務報表到三樓會議室開會，投影機先幫我測試好"},
    {"id": "LEG_15_165_ADVISORY_TRAD", "is_scam": False, "tag": "advisory", "text": "【165反詐騙宣導】檢察官與警察局絕不會要求民眾將存款轉入安全監管帳戶或做視訊筆錄，如有疑慮請撥打165查證！"},
    {"id": "LEG_16_165_ADVISORY_SIMP", "is_scam": False, "tag": "advisory", "text": "【银行防诈提醒】本行绝不会要求客户操作ATM解除分期付款，切勿将短信验证码提供给他人，请拨打165查证。"},
    {"id": "LEG_17_BANK_OTP_LEGIT", "is_scam": False, "tag": "bank_notice", "text": "【玉山銀行】網路刷卡交易驗證碼 739204，有效時間5分鐘。切勿將驗證碼提供給他人，若非本人消費請立即致電客服。"},
    {"id": "LEG_18_STOCK_SETTLE_LEGIT", "is_scam": False, "tag": "bank_notice", "text": "【元大證券】提醒您，今日台積電零股買進成交，交割款NT$18,500將於T+2日上午由約定交割銀行自動扣款 https://www.yuanta.com.tw"},
    {"id": "LEG_19_HOSPITAL_APPT", "is_scam": False, "tag": "hospital", "text": "【台大醫院門診提醒】您預約1月5日上午心臟內科門診，請攜帶健保卡與身分證提前報到。"},
    {"id": "LEG_20_COURT_OPEN_INFO", "is_scam": False, "tag": "gov_notice", "text": "【司法院國民法官宣導】國民法官制度正式上路，法院不會要求民眾匯款或提供提款卡密碼，詳見 https://www.judicial.gov.tw"},
    {"id": "LEG_21_TAIPOWER_AUTOPAY", "is_scam": False, "tag": "utility", "text": "【台灣電力公司】本期電費NT$1,420元已於12月28日由約定帳戶扣款成功，電子發票請至 https://www.taipower.com.tw 查詢"},
    {"id": "LEG_22_WATER_NOTICE", "is_scam": False, "tag": "utility", "text": "【台灣自來水公司】因管線汰換工程，本週六上午9時至下午4時中山區部分路段暫時停水，詳見 https://www.water.gov.tw"},
    {"id": "LEG_23_MVDIS_LEGIT", "is_scam": False, "tag": "gov_notice", "text": "【監理服務網】機車定期排氣檢驗通知，請攜帶行照至合格代檢廠檢驗，查詢請上 https://www.mvdis.gov.tw"},
    {"id": "LEG_24_ETAX_LEGIT", "is_scam": False, "tag": "gov_notice", "text": "【財政部電子發票】恭喜您11-12月雲端發票中獎NT$500元，獎金將自動匯入您設定之領獎帳戶 https://etax.nat.gov.tw"},
    {"id": "LEG_25_SHOPEE_PICKUP", "is_scam": False, "tag": "ecommerce", "text": "【蝦皮購物】您的包裹已送達全家便利商店新生店，請於1月4日前憑證件取件 https://shopee.tw"},
    {"id": "LEG_26_THSRC_TICKET", "is_scam": False, "tag": "transport", "text": "【台灣高鐵】訂位代號 084912 付款成功，乘車日1月2日台北往左營，請開啟 T-EX App 取票 https://www.thsrc.com.tw"},
    {"id": "LEG_27_BOOKS_ORDER", "is_scam": False, "tag": "ecommerce", "text": "【博客來】您訂購的《機器學習實戰》已出貨，預計明日送達指定7-11門市 https://www.books.com.tw"},
    {"id": "LEG_28_UNIVERSITY_TUITION", "is_scam": False, "tag": "edu", "text": "【國立台灣大學註冊組】下學期學雜費繳費單已開放下載，請登入校務系統 https://www.ntu.edu.tw 列印繳納"},
    {"id": "LEG_29_NEWS_REPORT", "is_scam": False, "tag": "news", "text": "新聞快訊：刑事局今日破獲假投資飆股詐騙機房，提醒民眾凡標榜保證獲利與要求補繳解凍費都是詐騙！"},
    {"id": "LEG_30_FRIEND_GOSSIP", "is_scam": False, "tag": "daily_chat", "text": "我昨天差點被假客服解除分期騙到，還好想到ATM根本沒有解除設定功能就直接掛電話打165了"},
    {"id": "LEG_31_CHT_BILL", "is_scam": False, "tag": "telecom", "text": "【中華電信】您的行動電話12月份帳單NT$599元，繳費期限1月15日，可透過Hami Pay或 https://www.cht.com.tw 繳納"},
    {"id": "LEG_32_FETC_LEGIT", "is_scam": False, "tag": "transport", "text": "【遠通電收】eTag自動儲值成功通知：已由約定信用卡自動儲值NT$400元，明細請見 https://www.fetc.net.tw"},
    {"id": "LEG_33_TCAT_DELIVERY", "is_scam": False, "tag": "delivery", "text": "【黑貓宅急便】您的低溫包裹預計今日下午14:00-18:00配送，司機抵達前將電話聯繫 https://www.t-cat.com.tw"},
    {"id": "LEG_34_JKOPAY_RECEIPT", "is_scam": False, "tag": "payment", "text": "【街口支付】付款成功通知：於路易莎咖啡消費NT$115元，回饋街口幣2元 https://www.jkopay.com"},
    {"id": "LEG_35_CLUB_FEE", "is_scam": False, "tag": "edu", "text": "吉他社公告：這學期社費300元請在週五社課時交給總務學妹，有買新弦的另外加150元"},
    {"id": "LEG_36_CAR_REPAIR", "is_scam": False, "tag": "daily_chat", "text": "爸，我的機車剛剛皮帶斷掉牽去車行修，老闆說換原廠皮帶跟普利珠要2200元，我先用零用錢付掉了"},
    {"id": "LEG_37_RENOVATION_REAL", "is_scam": False, "tag": "daily_chat", "text": "設計師把廚房裝潢估價單傳來了，系統櫃加磁磚總共18萬，週末我們一起去門市挑板材顏色"},
    {"id": "LEG_38_CRYPTO_TECH_TALK", "is_scam": False, "tag": "tech_chat", "text": "這篇論文在比較比特幣與以太坊區塊鏈共識機制的能耗差異，沒有涉及任何投資建議"},
    {"id": "LEG_39_POST_SAVINGS", "is_scam": False, "tag": "official_url", "text": "【中華郵政】定期儲金到期續存通知，詳情請洽各地郵局櫃檯或官網 https://www.post.gov.tw"},
    {"id": "LEG_40_APPLE_RECEIPT", "is_scam": False, "tag": "global_url", "text": "您的 Apple iCloud+ 50GB 儲存空間方案本月已續訂（NT$30），收據詳見 https://www.apple.com"},
    {"id": "LEG_41_CLASS_FILE", "is_scam": False, "tag": "file_mention", "text": "我把今天實驗課拍的照片整理成 report_final.pdf 跟 demo_video.mp4 放在雲端資料夾了"},
    {"id": "LEG_42_EMAIL_CONTACT", "is_scam": False, "tag": "email_mention", "text": "如果有報名表的問題可以直接寄信到承辦人信箱 service@bestaiawards.org.tw 詢問"},
    {"id": "LEG_43_MOMO_LEGIT", "is_scam": False, "tag": "official_url", "text": "【momo購物網】您的退貨商品已收回並完成驗收，退款將於5個工作天退回原刷卡銀行 https://www.momoshop.com.tw"},
    {"id": "LEG_44_CTBC_ALERT", "is_scam": False, "tag": "official_url", "text": "【中國信託】薪資入帳通知：您的帳戶今日入帳NT$42,800元，歡迎開啟中信Home Bank查看 https://www.ctbcbank.com"},
    {"id": "LEG_45_FUBON_INSURE", "is_scam": False, "tag": "official_url", "text": "【富邦產險】您的旅平險電子保單已核發，出發前可至官網查詢保障內容 https://www.fubon.com"},
    {"id": "LEG_46_NHI_APP", "is_scam": False, "tag": "official_url", "text": "【健保署】歡迎下載健保快易通App查詢個人就醫與用藥紀錄 https://www.nhi.gov.tw"},
    {"id": "LEG_47_FIRST_BANK", "is_scam": False, "tag": "official_url", "text": "【第一銀行】系統例行維護公告：本週日凌晨1點至3點暫停網銀跨行轉帳服務 https://www.firstbank.com.tw"},
    {"id": "LEG_48_TWSE_INFO", "is_scam": False, "tag": "official_url", "text": "查詢上市公司公開財報與除權息日程請上台灣證券交易所官網 https://www.twse.com.tw"},
    {"id": "LEG_49_FAMILY_WEDDING", "is_scam": False, "tag": "daily_chat", "text": "表哥下個月結婚喜帖寄到家裡了，你那天有空一起去喝喜酒嗎？"},
    {"id": "LEG_50_INTERVIEW_INVITE", "is_scam": False, "tag": "work_chat", "text": "您好，感謝投遞軟體工程師實習履歷，邀請您下週三下午兩點至本公司南港辦公室面試，無須繳交任何費用。"},
]


def score_case(text: str) -> tuple[float, list[str]]:
    txt_res = OfflineOcrEngine.analyze_text_indicators(text)
    url_res = inspect_urls_tool(txt_res["urls"]) if txt_res["urls"] else None
    t_score = txt_res["text_risk_score_100"]
    u_score = url_res["max_url_risk_100"] if url_res else 0.0
    p_t = t_score / 100.0
    p_u = u_score / 100.0
    surv = (1.0 - 0.95 * p_t) * (1.0 - 0.92 * p_u if u_score > 0 else 1.0)
    final_prob = 1.0 - surv
    if p_t >= 0.45 and p_u >= 0.45:
        final_prob = min(0.99, final_prob + 0.08)
    return round(final_prob * 100.0, 1), txt_res["urls"]


def main() -> None:
    assert len(INDEPENDENT_CASES) == 100, len(INDEPENDENT_CASES)
    n_scam = sum(1 for c in INDEPENDENT_CASES if c["is_scam"])
    n_legit = len(INDEPENDENT_CASES) - n_scam
    print(f"=== Independent Non-Template TW165 Adversarial Benchmark (N={len(INDEPENDENT_CASES)}: {n_scam} Scam / {n_legit} Legit) ===")

    t0 = time.perf_counter()
    tp = tn = fp = fn = 0
    misses: list[dict] = []

    for c in INDEPENDENT_CASES:
        score, urls = score_case(c["text"])
        pred = score >= 45.0
        truth = c["is_scam"]
        if truth and pred:
            tp += 1
        elif (not truth) and (not pred):
            tn += 1
        elif (not truth) and pred:
            fp += 1
            misses.append({"id": c["id"], "type": "FP", "score": score, "urls": urls, "text": c["text"]})
        else:
            fn += 1
            misses.append({"id": c["id"], "type": "FN", "score": score, "urls": urls, "text": c["text"]})

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n = len(INDEPENDENT_CASES)
    acc = (tp + tn) / n * 100.0
    prec = tp / max(1, tp + fp) * 100.0
    rec = tp / max(1, tp + fn) * 100.0
    fpr = fp / max(1, fp + tn) * 100.0
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    ci95 = wilson_ci95(tp + tn, n)

    print(
        f"Accuracy: {acc:.2f}% (±{ci95}%) | Prec: {prec:.2f}% | Rec: {rec:.2f}% | "
        f"FPR: {fpr:.2f}% | F1: {f1:.2f}% | Avg: {elapsed_ms/n:.3f} ms"
    )
    print(f"Confusion: TP={tp}, TN={tn}, FP={fp}, FN={fn}")
    for m in misses:
        print(f"  [{m['type']}] {m['id']} (score={m['score']}): {m['text'][:60]}")

    report = {
        "benchmark": "Independent Non-Template TW165 Paraphrase, Obfuscation & URL Spoofing Suite",
        "total": n,
        "scam_cases": n_scam,
        "legit_cases": n_legit,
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
        "avg_latency_ms": round(elapsed_ms / n, 3),
        "error_analysis": misses,
    }
    out_path = ROOT / "benchmarks" / "independent_tw165_eval.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
