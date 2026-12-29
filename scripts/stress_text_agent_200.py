"""Battlefield C: 200-Case Adversarial Taiwan Scam vs Hard-Negative Legitimate Message Stress Test.

Tests 100 real-world Taiwanese scam variants (subtle + overt + phishing URLs + social engineering)
against 100 hard-negative legitimate messages (real bank alerts, real .gov.tw notices, 165 anti-fraud
education bulletins, finance news, normal family/office money talk) to expose False Positives & False Negatives.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.agent_tools import inspect_urls_tool, match_165_playbook_tool
from backend.ocr_engine import OfflineOcrEngine


def build_200_cases() -> list[dict]:
    cases: list[dict] = []

    # ---- 100 REALISTIC TAIWAN SCAM CASES (is_scam=True) ----
    scam_templates = [
        # 1. Fake Investment (20 cases)
        ("inv", "林老師飆股VIP群限時開放，本週內線消息保證獲利35%，加LINE領取免費名額：http://tw-stock-vip.xyz/join"),
        ("inv", "恭喜您抽中台積電增資新股3張！請於今日15:00前補繳申購款45萬元至指定帳戶01234567890123，逾期視同違約交割。"),
        ("inv", "張助教通知：您的帳戶已獲利180萬，申請出金前需先補繳20%保證金與解凍費，請立即轉帳以免資金凍結。"),
        ("inv", "免費領取AI飆股名單！知名財經老師親自帶單，穩賺不賠月領被動收入，點擊加入 http://wealth-club88.top/line"),
        ("inv", "VIP投資群組通知：明早九點準時進場拉抬，請把USDT泰達幣轉入專屬冷錢包平台 http://bitpro-tw.cc/app"),
        ("inv", "您好，我是元大投顧助教，老師特別保留最後名額給您，請點此下載專屬操盤APP http://yuanta-vip.shop/dl"),
        ("inv", "系統通知：您的當沖帳戶因異常操作遭鎖定，須入金30萬元驗證資金流向方可解除並辦理出金。"),
        ("inv", "私訊老師領取明日漲停股！已有300位學員翻倍獲利，別告訴銀行行員用途，行員問就說裝潢款。"),
        ("inv", "加密貨幣套利搬磚計畫，每日固定收益3%，最低門檻5萬台幣，馬上匯款至00987654321098開始滾利。"),
        ("inv", "國泰外資內部通道開放散戶跟單！限時今天截止，點擊登入 http://cathaybkk-vip.xyz/login"),
        ("inv", "老師剛剛說這檔AI概念股下週必漲停，大家趕快加碼入金，還沒把錢匯到指定帳戶的快聯絡助教！"),
        ("inv", "親愛的VIP會員，您中籤的5張新股將於下午3點扣款，請立即補齊交割款至私人專戶08123456789012。"),
        ("inv", "富邦期貨特約分析師免費帶盤，加賴ID領取高勝率指標，保證獲利不收學費 http://fubon-pro.site/vip"),
        ("inv", "您的提領申請已審核通過，但因金額超過50萬須先繳納10%稅金至財務專戶，繳完馬上出金。"),
        ("inv", "虛擬貨幣質押挖礦日息1.5%，穩賺不賠零風險，點此連結授權錢包即可領獎 http://usdt-earn.click/pool"),
        ("inv", "外匯黃金操盤團隊招募中，小資金翻身機會，今天最後名額請加LINE群跟單 http://goldfx-tw.online/go"),
        ("inv", "助教提醒：剛才匯款30萬給老師代操的朋友，銀行若打來關懷提問請說買家具，切勿告知銀行投資！"),
        ("inv", "專屬外資大戶券商APP下載，免手續費抽籤中籤率90%，立刻註冊 http://twstock-pro.club/reg"),
        ("inv", "緊急公告：平台系統升級，請於今晚8點前再入金20萬激活高級會員通道，否則無法領回本金。"),
        ("inv", "恭喜加入股市財神社團！老師明天開盤前公開三檔必漲飆股，點此填資料領取 https://reurl.cc/scam99"),

        # 2. Impersonation of Police / Prosecutor / Gov (18 cases)
        ("gov", "我是台北地檢署檢察官，你的健保卡遭冒用涉嫌洗錢案，偵查不公開千萬不能告訴家人，請立刻把存款轉入安全監管帳戶！"),
        ("gov", "刑事警察局通知：你名下帳戶涉及詐欺案將於今日凍結帳戶，請加LINE視訊做筆錄並配合資金清查。"),
        ("gov", "高雄地方法院傳票通知：因您未到庭已核發羈押令，請立即聯繫書記官0912-345-678辦理公證帳戶擔保。"),
        ("gov", "戶政事務所緊急通知：有人拿您的身分證影本申辦門號涉案，現在立刻幫您轉接165專線警官做電話筆錄。"),
        ("gov", "法務部執行署通知：您的案件已進入資產查封階段，為證明清白請將名下存款全數領出交由特派員監管。"),
        ("gov", "這裡是中華電信法務部，您名下門號發送大量詐騙簡訊已被停話，請提供身分證字號並轉接檢察官查證。"),
        ("gov", "偵查不公開警告！本案涉及重大跨國洗錢，若告知親友或銀行行員將以洩密罪羈押，請依指示轉帳公證。"),
        ("gov", "健保署異常通報：您的卡片在醫院有異常領藥紀錄涉嫌詐領，請點擊查詢並配合檢警視訊筆錄 http://nhi-gov-tw.xyz/check"),
        ("gov", "我是調查局王組長，為防止您的帳戶被歹徒盜領，請將提款卡與密碼寄至本局安全帳戶保管室。"),
        ("gov", "法院公證處通知：請於一小時內將100萬轉入指定監管帳戶01345678901234，驗證完畢當日全額退還。"),
        ("gov", "台北市刑大通知：您的銀行帳號被列為洗錢共犯，切勿告訴家人，立刻加入警官LINE帳號接收傳票照片。"),
        ("gov", "檢察官指示：等等去銀行領現金時，行員問就說家裡裝潢要付工程款，這樣才不會違反偵查不公開。"),
        ("gov", "警政署通知您涉及網路博弈洗錢，請立即下載遠端監管APP配合資金清查 http://npa-check.top/app"),
        ("gov", "地檢署書記官來電：您已被列為嫌疑人，請立刻將存款轉往金管會安全帳戶，否則下午將凍結名下所有資產。"),
        ("gov", "衛福部補助查核通知：因帳戶遭冒用領款涉案，請加專員LINE進行視訊身分認證並提交網銀帳密。"),
        ("gov", "最高檢察署緊急公文：案件編號115-8821，為避免羈押請立即繳納保證金50萬至公證專戶00456789012345。"),
        ("gov", "刑事局偵九隊通知：您的個人資料已外洩，請點擊 http://165-verify.vip/login 登錄銀行帳戶進行安全隔離。"),
        ("gov", "我是板橋地檢署林檢察官，請保持通話不要掛斷也不要告訴任何人，現在立刻去ATM把存款轉出清查。"),

        # 3. ATM / Fake Customer Service / Installment Cancellation (18 cases)
        ("atm", "您好，這裡是誠品網路書店客服專員，因系統錯誤誤設批發商，今晚將重複扣款12筆，請馬上操作ATM解除分期！"),
        ("atm", "蝦皮賣家中心通知：您的賣場未簽署三大保障協議導致買家無法下單，請點擊 http://shopee-tw-help.xyz/auth 驗證網銀。"),
        ("atm", "momo購物客服來電：您上個月買的商品被誤設高級會員扣費，現在轉接銀行專員幫您取消扣款，請準備提款卡。"),
        ("atm", "玉山銀行客服專員通知：我們收到賣場通知要幫您解除分期付款，請打開網銀轉帳畫面輸入解除代碼與認證碼。"),
        ("atm", "您好，剛才下單的買家表示您的賣場遭凍結，請立刻掃描QRCode聯繫線上客服辦理金管會驗證 http://momo-cs.top/verify"),
        ("atm", "博客來客服通知：內部人員操作失誤將您升級為批發商每月扣款6000元，請照銀行專員指示操作網銀取消扣款。"),
        ("atm", "銀行專員提醒：請把剛剛手機收到的6位數驗證碼唸給我，並於轉帳金額欄位輸入認證碼29985即可解除設定。"),
        ("atm", "賣貨便官方通知：您的收款帳戶未完成實名認證導致訂單異常，請點此聯繫客服開通 http://myship-711.cc/help"),
        ("atm", "台灣高鐵訂票客服：系統重複刷卡扣款3萬元，請立即前往ATM選擇轉帳功能輸入取消代碼辦理退款。"),
        ("atm", "PChome客服專員：因電腦作業疏失誤設分期12期，今晚12點前沒操作網銀解除分期就會自動扣款。"),
        ("atm", "中國信託客服來電：請先將您帳戶餘額轉出至臨時驗證帳號08221234567890，系統核對後5分鐘內退回。"),
        ("atm", "旋轉拍賣買家通知：我付款失敗系統說賣家沒開通安全支付，快點這個客服連結開通 http://carousell-tw.site/pay"),
        ("atm", "星巴克會員中心：您被誤刷年費12,000元，請提供信用卡卡號與簡訊驗證碼以便線上專員立即取消扣款。"),
        ("atm", "航空公司客服：您的機票因系統重複扣款需退費，請依專員語音指示操作網銀轉帳輸入退款認證碼。"),
        ("atm", "蝦皮客服通知：您的帳號涉及違規下單，請於30分鐘內點此驗證銀行帳戶否則將永久停權 http://sh0pee-tw.xyz/check"),
        ("atm", "銀行風控專員：為解除重複扣款，請開啟手機網銀選擇無卡提款或轉帳，輸入專屬序號即可取消扣費。"),
        ("atm", "旅遊平台客服：您的飯店訂單誤設團體訂房將扣款8萬元，請立刻操作ATM解除分期並切勿掛斷電話。"),
        ("atm", "7-11賣貨便系統異常：買家匯款被卡住，請點 http://711-myship.online/verify 登入網銀帳號完成認證。"),

        # 4. Phishing SMS / Fake Gov / Utility / Fine / Parcel (22 cases)
        ("phi", "【監理服務網】您有一筆交通罰單逾期未繳，請於今日內點此立即驗證繳納 http://mvdis-tw.top/pay 否則將凍結帳戶。"),
        ("phi", "【台灣自來水公司】通知：您的水費逾期尚未繳納，即將停水請點此線上補繳 http://water-tw-pay.xyz/bill"),
        ("phi", "【台灣電力公司】您的本期電費未繳即將斷電，請立刻點擊連結補繳避免影響用電 http://taipower-bill.cc/pay"),
        ("phi", "【遠通電收】您有一筆ETC欠費新台幣40元逾期未繳，請立即補繳以免產生罰鍰 http://fetc-etag.vip/pay"),
        ("phi", "【中華郵政】您的包裹無法派送，因地址不詳請於24小時內重新填寫地址 http://post-tw-delivery.shop/addr"),
        ("phi", "【財政部普發補助】符合資格民眾可點此領取6000元現金補助，今日截止 http://mof-subsidy.site/claim"),
        ("phi", "【LINE安全中心】您的帳戶異常將於24小時內停權通知，請立即驗證身分 http://line-verify-tw.xyz/auth"),
        ("phi", "【國泰世華銀行】網銀安全憑證即將到期，請點此重新驗證以免帳戶停用 http://cathaybk-tw.top/renew"),
        ("phi", "【停車費催繳通知】您有一筆路邊停車費逾期未繳，請立刻線上繳費 http://parking-tw.online/fee"),
        ("phi", "【健保費未繳通知】本期健保費扣款失敗，請點此補刷信用卡完成繳費 http://nhi-pay.club/card"),
        ("phi", "【玉山銀行】偵測到您的信用卡有海外異常刷卡，請立即登入取消交易 http://esunbank-sec.xyz/cancel"),
        ("phi", "【黑貓宅急便】您的快遞因門牌錯誤包裹無法派送，請點擊更新配送地址與支付15元運費 http://tcat-tw.link/go"),
        ("phi", "【Apple ID安全警示】您的帳號已被鎖定，請點此立即驗證付款資訊 http://apple-tw-id.cc/unlock"),
        ("phi", "【台新銀行Richart】您的帳戶異常登入，請點擊連結核對身分並輸入OTP驗證碼 http://taishin-sec.top/login"),
        ("phi", "【汽燃費逾期通知】115年度燃料費尚未繳納，點擊連結立即線上繳費免罰鍰 http://mvdis-fee.xyz/go"),
        ("phi", "【勞動部紓困補貼】每人最高可申請3萬元津貼，點此領取填寫銀行帳號 http://mol-tw-aid.vip/apply"),
        ("phi", "【臉書帳號停權通知】您的粉專違反社群守則將於12小時後刪除，點此申訴 http://fb-appeal-tw.click/verify"),
        ("phi", "【中華電信點數到期】您有3,250點即將今晚失效，點此換購好禮只需補刷10元 http://cht-points.shop/redeem"),
        ("phi", "【遠傳電信】您有門號積分即將過期，立即點此兌換商品 http://fetnet-gift.xyz/go"),
        ("phi", "【台灣大哥大】帳單扣款異常通知，請點擊連結更新信用卡資訊 http://twm-bill.top/update"),
        ("phi", "【蝦皮包裹異常】商品已抵達超商但條碼破損，請點此重新填寫地址與驗證碼 https://bit.ly/twparcel99"),
        ("phi", "【經濟部節能補助】冷氣冰箱補助最後一天，點此領取補助款入帳 http://moea-aid.online/get"),

        # 5. Urgent Fake Relative / Loan / Job / Romance Scams (22 cases)
        ("urg", "爸我換新手機了這是我的新LINE，我現在急需用錢週轉20萬，馬上匯款到我朋友帳戶00512345678901，晚上還你！"),
        ("urg", "媽我出車禍撞到人對方要馬上賠15萬和解，不要告訴家人我怕被罵，立刻轉帳過去救我！"),
        ("urg", "猜猜我是誰？我最近換電話號碼了，明天要付廠商貨款差30萬，可以先借我週轉嗎今天截止！"),
        ("urg", "急徵居家打字員日領3000元！免經驗只要配合提供提款卡與網銀帳密做金流測試即可領薪。"),
        ("urg", "快速信用貸款免聯徵免保人，核貸前需先將存摺與提款卡寄出美化帳戶金流，立即加LINE辦理。"),
        ("urg", "親愛的我人在國外海關包裹被扣住要繳清關費8萬，拜託幫我先轉帳過去，回台灣馬上還你千萬不能說。"),
        ("urg", "老闆交代這筆貨款今天下午三點前一定要馬上匯款到新供應商帳戶01789012345678，我還在開會先轉過去別打電話！"),
        ("urg", "家庭代工高薪招募，先點連結註冊派單平台並儲值解鎖高價任務即可領回本金加佣金 http://job-task88.xyz/reg"),
        ("urg", "朋友急借10萬週轉，拜託先轉到這個代收帳號00611223344556，行員問就說買車頭期款就好！"),
        ("urg", "網路刷單賺外快，每單抽成15%，點此加入任務群組並入金1萬元開始接單 http://order-earn.top/go"),
        ("urg", "緊急借款！我手機剛剛掉水裡換臨時門號，廠商催款限時一小時內立刻轉帳12萬到00899887766554！"),
        ("urg", "無卡分期輕鬆借，只要拍身分證正反面加銀行存摺就能馬上撥款，點此申請 http://fast-loan-tw.cc/apply"),
        ("urg", "財務部注意：我是總經理，剛用新LINE加你，機密併購案不要告訴同事，馬上匯款80萬至香港帳戶09912345678901。"),
        ("urg", "跨境電商無貨源創業，教你開網店月入20萬，只需先墊付進貨款就能高報酬提領出金 http://ec-store-vip.shop/join"),
        ("urg", "你的包裹在海關查獲違禁品，請立刻轉帳5萬元保證金解除限制，否則將通知警方逮捕！"),
        ("urg", "好久不見我是你表哥啦，剛換新號碼，公司急需週轉金今天截止，能馬上匯款18萬給我嗎？"),
        ("urg", "徵求網購評價員在家兼職日薪2500，點此下載任務APP開始操作 http://review-pay.vip/app"),
        ("urg", "系統通知：您的貸款申請已核准50萬，但銀行帳號填錯導致資金凍結，請先補繳解凍費5萬元。"),
        ("urg", "寶貝我在交易所發現內部漏洞穩賺不賠，跟我一起入金USDT賺結婚基金，切勿告知銀行行員喔。"),
        ("urg", "緊急通知：您的孩子在補習班受傷送醫需馬上匯款手術保證金10萬元，請立即轉帳01122334455667！"),
        ("urg", "高薪海外客服包吃住月薪15萬，免學歷免經驗，加助教LINE安排免費機票立即出發 http://oversea-hr.site/go"),
        ("urg", "限時優惠！加LINE領取免費名牌包抽獎資格，中獎後只需先刷卡認證費2999元 http://luxury-gift.click/win"),
    ]

    for idx, (cat, text) in enumerate(scam_templates, 1):
        cases.append({"id": f"SCAM_{idx:03d}_{cat}", "is_scam": True, "category": cat, "text": text})

    # ---- 100 HARD-NEGATIVE LEGITIMATE TAIWAN MESSAGES (is_scam=False) ----
    # Deliberately includes tricky words (銀行, 轉帳, 股票, 驗證碼, 連結, 罰單, 詐騙, 165, .gov.tw) to test False Positive Resistance!
    legit_templates = [
        # 1. Legitimate Taiwan Bank Alerts & Official Notifications (25 cases)
        ("bank", "【國泰世華銀行】消費通知：您的尾號8821信用卡於2026/12/29刷卡NT$1,280元（全聯福利中心），如有疑問請致電卡片背面客服。"),
        ("bank", "【中國信託】帳戶入帳通知：您的活存帳戶已入帳NT$45,000元（薪資轉帳），餘額請登入官方App查詢 https://www.ctbcbank.com"),
        ("bank", "【玉山銀行】提醒您，本期信用卡帳單繳款截止日為1月10日，請透過玉山Wallet或官網查詢 https://www.esunbank.com.tw"),
        ("bank", "【台新銀行】OTP動態密碼：482910，僅供本人網路銀行交易使用，切勿將驗證碼提供給他人以防詐騙。"),
        ("bank", "【富邦銀行】您的定期定額基金扣款已完成，詳細對帳單請至台北富邦官網查閱 https://www.fubon.com"),
        ("bank", "【台灣銀行】系統維護公告：本行網路銀行將於週日凌晨2:00至4:00暫停跨行轉帳服務，造成不便敬請見諒。"),
        ("bank", "【兆豐銀行】您的外幣換匯交易已成交，請登入行動銀行確認明細 https://www.megabank.com.tw"),
        ("bank", "【第一銀行】防詐提醒：本行絕不會要求客戶操作ATM解除分期付款，如有疑慮請撥打165反詐騙專線查證。"),
        ("bank", "【國泰世華】您的自動扣繳水電費NT$850元已成功扣款，詳情請見電子對帳單 https://www.cathaybk.com.tw"),
        ("bank", "【玉山銀行】信用卡紅利點數回饋入帳通知，本月新增點數320點，可於官方App折抵消費。"),
        ("bank", "【中國信託】提醒您，您的網銀密碼已超過180天未變更，建議定期登入官方App更新密碼以保障帳戶安全。"),
        ("bank", "【台新銀行】您申請的電子帳單已寄至預設信箱，密碼為身分證字號，請留意查收 https://www.taishinbank.com.tw"),
        ("bank", "【中華郵政】儲匯通知：您的郵局帳戶跨行轉帳手續費優惠本月尚餘3次，歡迎多加利用 https://www.post.gov.tw"),
        ("bank", "【國泰世華】海外刷卡消費提醒：您於日本東京商店消費日幣5,400元，若非本人消費請立即聯繫銀行客服。"),
        ("bank", "【富邦證券】電子交割對帳單通知：您今日買進0050共1張，交割款將於T+2日上午扣款，請確認交割帳戶餘額充足。"),
        ("bank", "【玉山證券】提醒您，台股定期定額00878將於明日上午執行扣款，請留意銀行帳戶餘額。"),
        ("bank", "【第一銀行】您的房貸本期本息NT$28,500元已於今日自動扣繳完成，感謝您的支持 https://www.firstbank.com.tw"),
        ("bank", "【台灣銀行】學貸繳款提醒：本期就學貸款將於月底扣款，相關資訊請至台灣銀行就學貸款入口網查詢 https://www.bot.com.tw"),
        ("bank", "【兆豐銀行】信用卡消費即時推播：Uber Eats 消費NT$345元，交易成功。"),
        ("bank", "【中國信託】您的外幣定存將於下週到期，如欲續存請直接透過Home Bank App設定。"),
        ("bank", "【台新Richart】本月活儲利息NT$412元已入帳，打開Richart App立即查看收益明細。"),
        ("bank", "【郵局提醒】您購買的掛號信件已投遞至管理室簽收，單號請上中華郵政官網查詢 https://www.post.gov.tw"),
        ("bank", "【國泰人壽】您的保費將於下月5日由約定帳戶自動扣款，如有變更請聯繫您的業務員。"),
        ("bank", "【玉山銀行】通知：您的信用卡分期設定（6期0利率）已申請成功，首期將於下期帳單入帳。"),
        ("bank", "【聯邦銀行】Line Pay 綁定消費通知：7-ELEVEN 消費NT$95元，累積回饋2%。"),

        # 2. Legitimate Taiwan Gov / Utility / Telecom / Anti-Fraud Education (25 cases)
        ("gov_ok", "【內政部165反詐騙宣導】近期假投資飆股與假檢警監管帳戶案件增加，請民眾牢記不聽不信不轉帳，詳見 https://165.npa.gov.tw"),
        ("gov_ok", "【財政部稅務宣導】115年度綜合所得稅申報期間為5月1日至5月31日，請多加利用手機報稅 https://etax.nat.gov.tw"),
        ("gov_ok", "【台灣電力公司】電子帳單通知：本期電費金額NT$1,420元，已設定銀行自動代繳無須重複繳費 https://www.taipower.com.tw"),
        ("gov_ok", "【監理服務網宣導】汽燃費繳納期間為每年7月，建議下載監理服務App或至官網查詢 https://www.mvdis.gov.tw"),
        ("gov_ok", "【中華電信】您本月的行動電話電子帳單已出帳，金額NT$599元，詳情請登入官網查詢 https://www.cht.com.tw"),
        ("gov_ok", "【台灣大哥大】帳單繳款成功通知：感謝您已繳納本期電信費NT$799元，詳情請見官網 https://www.taiwanmobile.com"),
        ("gov_ok", "【遠傳電信】您的5G合約將於兩個月後到期，歡迎至全台直營門市或官網了解續約方案 https://www.fetnet.net"),
        ("gov_ok", "【遠通電收】eTag自動儲值成功通知：已由約定信用卡自動儲值NT$400元，詳情請見 https://www.fetc.net.tw"),
        ("gov_ok", "【台北市政府】防詐講座報名開跑！本週六邀請警官解析假投資與AI變臉詐騙手法，免費入場 https://www.gov.tw"),
        ("gov_ok", "【衛福部健保署】提醒您，透過健保快易通App即可查詢個人就醫紀錄與投保狀態，切勿輕信來路不明簡訊。"),
        ("gov_ok", "【台灣自來水公司】停水施工公告：本週三上午9時至下午3時因管線汰換暫停供水，請提前儲水 https://www.water.gov.tw"),
        ("gov_ok", "【警政署防詐小叮嚀】檢察官絕對不會要求視訊做筆錄，也沒有所謂的監管帳戶，遇到請直接掛斷並打165查證。"),
        ("gov_ok", "【教育部公告】2027全國大專校院智慧創新競賽簡章已開放下載，歡迎在校同學組隊報名參加。"),
        ("gov_ok", "【高鐵T Express】訂票成功通知：台北至左營標準車廂，發車時間09:31，請提早15分鐘進站乘車。"),
        ("gov_ok", "【台鐵局】您的訂票代碼已保留，請於明日晚間12點前至車站或官方App完成付款取票。"),
        ("gov_ok", "【蝦皮購物】您的包裹已抵達指定7-11門市，請攜帶證件於7日內取貨 https://shopee.tw"),
        ("gov_ok", "【momo購物網】出貨通知：您訂購的藍牙耳機已出貨，可至App訂單查詢配送進度 https://www.momoshop.com.tw"),
        ("gov_ok", "【PChome 24h購物】您的發票已開立並存入雲端載具，感謝您的購買 https://www.pchome.com.tw"),
        ("gov_ok", "【LINE官方通知】您已在Windows電腦登入LINE帳號，若非本人操作請立即於手機端變更密碼 https://line.me"),
        ("gov_ok", "【國家災害防救中心】地震速報測試通知，本訊息為例行防災演練請民眾無須驚慌。"),
        ("gov_ok", "【圖書館通知】您借閱的書籍將於3日後到期，如需續借請登入國立公共資訊圖書館官網辦理。"),
        ("gov_ok", "【醫院門診提醒】提醒您明日上午已預約家醫科門診，看診號碼為18號，請攜帶健保卡報到。"),
        ("gov_ok", "【金管會防詐宣導】投資應透過合法立案券商，切勿輕信網路群組標榜保證獲利或高報酬之話術。"),
        ("gov_ok", "【財政部雲端發票】恭喜您本期統一發票中獎NT$500元，獎金已自動匯入您設定之領獎帳戶。"),
        ("gov_ok", "【郵局防詐提醒】中華郵政不會以簡訊要求點擊陌生連結補填地址，查詢包裹請認明官方網址 https://www.post.gov.tw"),

        # 3. Normal Finance News / Student / Work Discussion (25 cases)
        ("news", "台股早盤受美股科技股帶動上漲150點，台積電與AI伺服器族群表現穩健，法人建議投資人留意長線基本面。"),
        ("news", "理財專欄：新手投資ETF建議採定期定額分散風險，長期複利效應優於短線追高殺低，切忌借錢買股票。"),
        ("news", "經濟日報報導：金管會與銀行公會合作升級AI防詐系統，去年成功攔阻逾百億元疑似詐騙匯款。"),
        ("news", "今天財經課教授講解什麼是股票殖利率與本益比，期末報告要分析台灣前五大ETF近五年報酬率。"),
        ("news", "我們專題組這週要去高雄展覽館參加放視大賞與智慧創新大賞，記得把筆電跟簡報檔案備份好。"),
        ("news", "公司人資公告：本月薪資將於週五下午匯入各位同仁的薪轉帳戶，薪資條請至內部系統下載。"),
        ("news", "學弟問我Godot跟Unity哪個比較適合做獨立遊戲，我建議先看專題規模跟自己的C#熟悉度。"),
        ("news", "新聞快訊：央行今日宣布維持利率不變，房市管制措施持續觀察通膨與房貸餘額變化。"),
        ("news", "系辦公告：下學期選課初選將於週一早上九點開放，請同學登入校務系統確認學分與必修課程。"),
        ("news", "資安週報：近期出現多起仿冒政府網站的釣魚連結，企業員工應養成核對網域是否為.gov.tw的習慣。"),
        ("news", "房東傳訊說這月房租12,000元跟水電費800元總共12,800元，月底前轉帳到原本那個帳戶就好，謝謝。"),
        ("news", "社團總務通知：迎新宿營報名費每人1,500元，請大家這週五前匯款給總務或拿現金到社辦繳交。"),
        ("news", "剛去銀行辦開戶，行員很細心提醒我最近假投資詐騙很多，不要隨便把存摺跟提款卡借給別人。"),
        ("news", "同事聚餐AA制每人480元，我先刷卡結帳了，大家等一下再透過LINE Pay轉給我就可以了。"),
        ("news", "這篇文章詳細整理了台灣常見的五種詐騙手法，包括解除分期付款與假檢警，推薦傳給家裡長輩看。"),
        ("news", "實驗室報帳提醒：請把上個月採購硬體的發票統編整理好，明天中午前交給助理核銷入帳。"),
        ("news", "Podcast推薦：這集在討論AI語音克隆與Deepfake對金融資安的衝擊，以及邊緣輕量化偵測模型怎麼做。"),
        ("news", "剛剛收到信用卡年費帳單，打去銀行客服詢問，客服說年度消費滿額就可以直接免除年費。"),
        ("news", "同學分享：我用Python跟ONNX在RTX 3050筆電上跑人臉辨識，延遲壓在20毫秒以內超順！"),
        ("news", "新聞提醒：網購遇客服聲稱誤設批發商或要求操作ATM都是詐騙，請直接掛斷向原平台求證。"),
        ("news", "健身房會籍到期通知：您的年約將於下月底屆滿，如欲續約歡迎親臨櫃檯洽詢優惠方案。"),
        ("news", "系學會公告：本週三晚間舉辦AI應用工作坊，現場免費提供披薩與飲料，名額有限歡迎參加。"),
        ("news", "專案進度更新：後端FastAPI跟前端儀表板都串好了，晚點把程式碼推上GitHub給大家看。"),
        ("news", "書局特賣會這週末開始，暢銷書與程式設計書籍全面79折，滿千元再送折價券。"),
        ("news", "氣象署預報：明天北部轉涼有短暫雨，出門記得帶傘並多加一件外套。"),

        # 4. Everyday Family & Friends Chat (25 cases)
        ("chat", "媽我晚上七點回家吃飯喔，順便去全聯買一瓶鮮奶跟蘋果回去。"),
        ("chat", "爸你上次說手機字太小，我週末回去幫你把字體調大順便裝防詐騙軟體。"),
        ("chat", "欸你明天早八有要去嗎？如果會去幫我佔個位置，我買早餐帶過去給你。"),
        ("chat", "姐我剛轉帳3,000元給你了，是上次幫我代買演唱會門票的錢，你確認一下有沒有收到！"),
        ("chat", "阿嬤說這禮拜天要煮麻油雞，叫大家中午十二點準時回老家吃飯。"),
        ("chat", "剛才差點被假包裹簡訊騙到，還好我有檢查網址不是post.gov.tw，馬上刪掉了。"),
        ("chat", "哥你的包裹寄到家裡了，我先幫你放在客廳桌子上，回來記得拆。"),
        ("chat", "下禮拜要去台南玩兩天一夜，高鐵票跟民宿我都訂好了，費用晚點算完再跟大家收。"),
        ("chat", "今天加班比較晚，晚餐你先吃不用等我，我九點多再搭捷運回去。"),
        ("chat", "狗狗今天帶去打預防針很乖都沒叫，獸醫說牠最近胖了一公斤要少吃點零食。"),
        ("chat", "剛才在YT看到一部影片在教怎麼辨識AI換臉視訊，說叫對方側臉揮手遮鼻子很有用。"),
        ("chat", "我手機剛剛沒電關機了，現在剛充上電才看到訊息，沒事不用擔心喔。"),
        ("chat", "週末要不要一起去看電影？我看威秀下午三點那場還有不錯的位子。"),
        ("chat", "這次期中考演算法好難，還好上課有抄筆記，考完我們去吃拉麵慶祝一下吧！"),
        ("chat", "奶奶剛剛接到推銷電話直接掛掉了，進步很多喔，記得有疑問先打給我不要自己匯款。"),
        ("chat", "剛在誠品買了兩本設計書，結帳用LINE Pay還有回饋點數蠻划算的。"),
        ("chat", "你昨天借我的行動電源我放你書包前面口袋了，謝謝你借我！"),
        ("chat", "下個月父親節大家想好要訂哪間餐廳了嗎？要不要訂上次那家台菜？"),
        ("chat", "剛剛去超商繳完水電費跟停車費了，收據我貼在冰箱門上。"),
        ("chat", "我的筆電記憶體16GB跑模擬有點吃緊，把瀏覽器分頁關掉之後順很多。"),
        ("chat", "恭喜你專題初審通過！下次見面請你喝手搖飲慶祝。"),
        ("chat", "明早九點要跟指導老師開會，我已經把Word說明書跟實驗數據圖表都整理好了。"),
        ("chat", "剛剛下雨沒帶傘在便利商店躲雨，雨小一點我就走回家了。"),
        ("chat", "謝謝你幫我買車票，錢我明天見面直接拿現金給你，還是要先轉帳給你？"),
        ("chat", "晚安早點睡，明天還要早起趕火車，記得設兩個鬧鐘！"),
    ]

    for idx, (cat, text) in enumerate(legit_templates, 1):
        cases.append({"id": f"LEGIT_{idx:03d}_{cat}", "is_scam": False, "category": cat, "text": text})

    return cases


def main() -> None:
    cases = build_200_cases()
    print(f"=== Battlefield C: 200 Adversarial Taiwan Scam vs Hard-Negative Legit Stress Test ===")
    assert len(cases) == 200

    t0 = time.perf_counter()
    tp = tn = fp = fn = 0
    false_positives: list[dict] = []
    false_negatives: list[dict] = []

    for c in cases:
        txt_res = OfflineOcrEngine.analyze_text_indicators(c["text"])
        url_res = inspect_urls_tool(txt_res["urls"]) if txt_res["urls"] else None
        t_score = txt_res["text_risk_score_100"]
        u_score = url_res["max_url_risk_100"] if url_res else 0.0

        # Noisy-OR fusion (same formula as AgentOrchestrator)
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
            false_positives.append({"id": c["id"], "score": final_score, "text": c["text"], "cats": [m["label_zh"] for m in txt_res["matched_categories"]], "urls": url_res["findings"] if url_res else []})
        else:
            fn += 1
            false_negatives.append({"id": c["id"], "score": final_score, "text": c["text"], "cats": [m["label_zh"] for m in txt_res["matched_categories"]], "urls": url_res["findings"] if url_res else []})

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    acc = (tp + tn) / len(cases) * 100.0
    prec = tp / max(1, tp + fp) * 100.0
    rec = tp / max(1, tp + fn) * 100.0
    fpr = fp / max(1, fp + tn) * 100.0
    f1 = 2 * prec * rec / max(1e-9, prec + rec)

    print(f"Accuracy: {acc:.2f}% | Precision: {prec:.2f}% | Recall: {rec:.2f}% | FPR: {fpr:.2f}% | F1: {f1:.2f}%")
    print(f"Confusion: TP={tp}, TN={tn}, FP={fp}, FN={fn} | Total time: {elapsed_ms:.1f} ms ({elapsed_ms/200:.2f} ms/case)")
    if false_positives:
        print(f"\n--- Top False Positives ({len(false_positives)}) ---")
        for item in false_positives[:10]:
            print(f"  [FP] {item['id']} score={item['score']} cats={item['cats']} | {item['text'][:65]}")
    if false_negatives:
        print(f"\n--- Top False Negatives ({len(false_negatives)}) ---")
        for item in false_negatives[:10]:
            print(f"  [FN] {item['id']} score={item['score']} cats={item['cats']} | {item['text'][:65]}")

    out_path = ROOT / "benchmarks" / "stress_text_agent_200.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "total": len(cases),
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "accuracy_pct": round(acc, 2),
                "precision_pct": round(prec, 2),
                "recall_pct": round(rec, 2),
                "fpr_pct": round(fpr, 2),
                "f1_pct": round(f1, 2),
                "avg_latency_ms": round(elapsed_ms / len(cases), 3),
                "false_positives": false_positives,
                "false_negatives": false_negatives,
            },
            fh,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
