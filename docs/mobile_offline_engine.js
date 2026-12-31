/* ScamShield Edge v2.4 — 100% On-Device Offline Mobile Forensics Engine (Zero Server Required)
 *
 * Runs directly inside Android Chrome / iOS Safari even in Airplane Mode:
 * 1. Adversarial Text Normalizer (NFKC full-width, zero-width stripping, Simplified->Traditional, CJK spacing collapse)
 * 2. Taiwan 165 Structural Concept-Pair Scam Analyzer + Anti-Fraud Advisory Dampener (< 1 ms)
 * 3. Unified Offline URL Inspector (`@` credential spoofing, arbitrary TLDs, typo-squatting, zero false alarm on linebank/sketchup/post.ch)
 * 4. Pure-Canvas Digital Signal Image Forensics (ELA q=85 residual + sharpness asymmetry)
 */

window.ScamShieldOffline = (function () {
  const OFFICIAL_DOMAINS = [
    "gov.tw", "edu.tw", "npa.gov.tw", "165.npa.gov.tw", "mvdis.gov.tw", "nat.gov.tw", "etax.nat.gov.tw",
    "post.gov.tw", "nhi.gov.tw", "mohw.gov.tw", "mol.gov.tw", "moea.gov.tw", "water.gov.tw", "taipower.com.tw",
    "cathaybk.com.tw", "cathayholdings.com", "ctbcbank.com", "esunbank.com.tw", "esunbank.com",
    "taishinbank.com.tw", "richart.tw", "fubon.com", "fubon.com.tw", "firstbank.com.tw", "megabank.com.tw",
    "bot.com.tw", "linebank.com.tw", "sinopac.com", "hncb.com.tw", "changhwabank.com", "tcb-bank.com.tw",
    "landbank.com.tw", "yuanta.com.tw", "kgi.com.tw", "jkopay.com", "ipass.com.tw", "twse.com.tw",
    "cht.com.tw", "taiwanmobile.com", "fetnet.net", "fetc.net.tw", "t-cat.com.tw",
    "shopee.tw", "momoshop.com.tw", "pchome.com.tw", "books.com.tw", "eslite.com", "7-11.com.tw",
    "famiport.com.tw", "thsrc.com.tw", "line.me", "google.com", "youtube.com", "apple.com",
    "microsoft.com", "github.com", "facebook.com", "instagram.com", "huggingface.co",
  ];

  const RISKY_TLDS = [
    ".xyz", ".top", ".cc", ".shop", ".online", ".vip", ".site", ".club", ".click", ".link",
    ".icu", ".buzz", ".work", ".live", ".loan", ".win", ".gq", ".tk", ".cfd", ".sbs", ".cyou", ".pw", ".fun",
  ];
  const DISTINCTIVE_BRANDS = [
    "cathay", "ctbc", "esun", "taishin", "fubon", "sinopac", "megabank", "firstbank", "linebank",
    "richart", "shopee", "sh0pee", "momoshop", "pchome", "mvdis", "etax", "taipower", "myship", "fetc", "twstock",
  ];
  const TOKEN_BRANDS = new Set(["gov", "post", "line", "etc", "etag", "nhi", "165", "momo", "cht", "twm", "fetnet", "mof", "mol", "npa"]);
  const GENERIC_TOKENS = new Set(["post", "gov", "line", "etc"]);
  const NON_DOMAIN_EXT = new Set(["jpg", "jpeg", "png", "gif", "webp", "mp3", "wav", "m4a", "mp4", "pdf", "exe", "onnx", "json", "py", "js", "zip"]);

  const S2T_SRC =
    "检钱请转账帐卢监警传羁侦开关冻结资产执书记证调卫税财务总经处违规罚单补贴节劳动医药诈骗录视讯话电门号办协议签认验证码银网风险紧通报联飙内线获领费额师团队专属买卖涨稳赚赔币矿质汇贷审缴纳约锁员级权点击链载软体脑机换亲爱车祸伤帮万亿块国际华东亚湾邮递顺丰猫虾诚铁订饭优惠奖礼积过时间钟岁儿妈爷婶叔们这为会对说问诉别绝无没从来进还发现实际样个条笔张辆双两几装业职佣评价薪酬垫货创店铺缉户臺賬証祕滙綫裏购提现充值内幕带单中签批发商银行卡密码存折联征兼职快递补贴抽奖亲属周转医院保密隐瞒柜台";
  const S2T_DST =
    "檢錢請轉帳帳盧監警傳羈偵開關凍結資產執書記證調衛稅財務總經處違規罰單補貼節勞動醫藥詐騙錄視訊話電門號辦協議簽認驗證碼銀網風險緊通報聯飆內線獲領費額師團隊專屬買賣漲穩賺賠幣礦質匯貸審繳納約鎖員級權點擊鏈載軟體腦機換親愛車禍傷幫萬億塊國際華東亞灣郵遞順豐貓蝦誠鐵訂飯優惠獎禮積過時間鐘歲兒媽爺嬸叔們這為會對說問訴別絕無沒從來進還發現實際樣個條筆張輛雙兩幾裝業職傭評價薪酬墊貨創店鋪緝戶台帳證秘匯線裡購提現充值內幕帶單中籤批發商銀行卡密碼存摺聯徵兼職快遞補貼抽獎親屬週轉醫院保密隱瞞櫃檯";
  const S2T_MAP = {};
  for (let i = 0; i < S2T_SRC.length; i++) S2T_MAP[S2T_SRC[i]] = S2T_DST[i];

  function normalizeUrlSource(raw) {
    if (!raw) return "";
    return String(raw)
      .normalize("NFKC")
      .replace(/[\u00ad\u034f\u061c\u180e\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]/g, "")
      .replace(/\[\s*\.\s*\]|\(\s*\.\s*\)|\(\s*dot\s*\)/gi, ".")
      .replace(/\bhxxps?(?=:\/\/)/gi, (m) => (m.toLowerCase().endsWith("s") ? "https" : "http"))
      .trim();
  }

  function normalizeScamText(raw) {
    let s = normalizeUrlSource(raw);
    if (!s) return "";
    const phrases = [
      ["联系", "聯繫"], ["联络", "聯絡"], ["这里", "這裡"], ["這里", "這裡"],
      ["家里", "家裡"], ["账户", "帳戶"], ["账号", "帳號"], ["转账", "轉帳"], ["台湾", "台灣"],
    ];
    for (const [a, b] of phrases) s = s.split(a).join(b);
    let out = "";
    for (const ch of s) out += S2T_MAP[ch] || ch;
    out = out
      .replace(/\bA[\s.\-_]+T[\s.\-_]+M\b/gi, "ATM")
      .replace(/\bL[\s.\-_]+I[\s.\-_]+N[\s.\-_]+E\b/gi, "LINE")
      .replace(/\bO[\s.\-_]+T[\s.\-_]+P\b/gi, "OTP")
      .replace(/\bU[\s.\-_]+S[\s.\-_]+D[\s.\-_]+T\b/gi, "USDT");
    const cjkNoise = /([\u4e00-\u9fff])[ \t\u3000·•・‧._\-*~|\\/]+(?=[\u4e00-\u9fff])/g;
    out = out.replace(cjkNoise, "$1").replace(cjkNoise, "$1");
    out = out
      .replace(/([\u4e00-\u9fff])[ \t\u3000]+(?=[A-Za-z0-9])/g, "$1")
      .replace(/([A-Za-z0-9])[ \t\u3000]+(?=[\u4e00-\u9fff])/g, "$1");
    return out;
  }

  const INTENT_PAIRS = [
    {
      id: "TW165-INV-01",
      name: "假投資／名師飆股帶單詐騙",
      score: 78,
      a: /(老師|助教|分析師|飆股|內線|外資|VIP群|當沖|增資|新股|申購|USDT|泰達幣|套利|挖礦|量化交易|操盤)/i,
      b: /(保證獲利|穩賺不賠|補繳|保證金|解凍費|出金|提現|轉帳|匯款|入金|充值|加LINE|加賴|裝潢款|抽中|中籤|指定帳戶|指定的帳號|專屬APP)/i,
      stage: "誘騙入金／假出金二次收割階段",
      next: "對方將要求補繳「保證金／稅金／解凍費」或指導你對銀行行員謊稱「裝潢款」。",
      steps: [
        "立刻停止任何匯款、面交或轉入 USDT，切勿再補繳保證金。",
        "凡標榜「老師帶單、保證獲利、專屬外資 APP」皆為假投資平台。",
        "保留匯款帳號與對話截圖，立即撥打 165 反詐騙專線報案。",
      ],
    },
    {
      id: "TW165-GOV-02",
      name: "假檢警／公務機關監管與拘提詐騙",
      score: 88,
      a: /(檢察官|地檢署|檢察署|刑事局|刑事警察|警察局|派出所|分局|警官|警員|員警|公安|法院|書記官|調查局|執行署|健保署|監管科)/i,
      b: /(洗錢|非法金流|黑錢|人頭戶|車手|偵查不公開|監管帳戶|安全帳戶|公證帳戶|指定帳戶|指定的帳號|指定帳號|把錢移到|凍結帳戶|羈押|拘提|通緝|收押|視訊.*筆錄|電話筆錄|不要告訴家人|提款卡|資金清查)/i,
      stage: "製造恐慌／隔離親友並誘導移轉存款",
      next: "對方會要求保持通話不掛斷、加 LINE 視訊筆錄，並要求領現金面交或轉帳到「安全／指定帳戶」。",
      steps: [
        "立刻掛斷！台灣檢察官與警察絕對不會用 LINE 視訊做筆錄，也不會要求把錢移到指定帳戶。",
        "立刻告訴身邊家人，千萬不要聽信「偵查不公開不能說」。",
        "直接撥打 165 或 110 反查確認。",
      ],
    },
    {
      id: "TW165-ATM-04",
      name: "假客服／解除分期與遠端螢幕分享詐騙",
      score: 80,
      a: /(客服|賣家中心|賣貨便|蝦皮|momo|誠品|博客來|PChome|旋轉拍賣|銀行專員|開啟螢幕分享|共享螢幕|AnyDesk|TeamViewer)/i,
      b: /(誤設批發商|重複扣款|解除分期|取消分期|三大保障|安全支付|實名認證|金流認證|取消扣款|操作ATM|網銀|認證碼|驗證碼|無卡提款|賣場.*凍結)/i,
      stage: "假冒客服恐嚇重複扣款／誘導操作網銀或開啟螢幕分享",
      next: "對方將假借「銀行專員」指示你在 ATM 或手機網銀輸入「解除代碼」（實際上是轉帳金額）或偷看 OTP。",
      steps: [
        "ATM 與手機網銀完全沒有「解除分期」或「驗證賣場」功能，並請立即關閉螢幕分享。",
        "直接掛斷電話，改由官方 App 內建客服查證訂單。",
        "切勿念出或顯示任何簡訊 OTP 驗證碼。",
      ],
    },
    {
      id: "TW165-PHI-05",
      name: "釣魚簡訊／假政府補助／假罰單與包裹連結",
      score: 74,
      a: /(監理服務網|罰單|罰鍰|水費|電費|遠通|ETC|通行費|中華郵政|包裹|普發補助|退稅|停權|憑證即將到期|點數到期|健保費|燃料費|汽燃費)/i,
      b: /(逾期未繳|即將停水|即將斷電|無法派送|重新填寫|立即驗證|線上補繳|線上繳費|輸入OTP|凍結帳戶|點此|點擊|http)/i,
      stage: "誘騙點擊免洗釣魚網站竊取信用卡與 OTP",
      next: "點擊連結後會跳出仿冒官網頁面，騙取你的信用卡號、網銀帳密與簡訊驗證碼。",
      steps: [
        "絕對不要點擊簡訊內的陌生網址或含 @ 偽裝連結，也不要輸入卡號與 OTP。",
        "台灣政府官網必定以 .gov.tw 結尾，請自行開啟官方 App 查詢。",
        "若已輸入信用卡資料，請立即致電發卡銀行掛失停卡。",
      ],
    },
    {
      id: "TW165-URG-03",
      name: "假親友急借錢／假求職與人頭帳戶詐騙",
      score: 76,
      a: /(換新手機|換電話號碼|舊手機壞了|猜猜我是誰|急需用錢|急需週轉|居家打字|網路刷單|搶單|免聯徵|總經理|老闆交代|海關.*扣|出車禍|受傷送醫|行員問就說|不要告訴家人)/i,
      b: /(馬上匯款|立刻轉帳|匯款|轉帳|把錢打到|週轉|不要告訴家人|提款卡|金融卡|網銀帳密|存摺|儲值|充值|解凍費|保證金|代收帳號|朋友帳戶|裝潢款)/i,
      stage: "利用緊急情緒或高薪誘餌騙取金流與人頭帳戶",
      next: "要求先轉帳急用、隱瞞行員用途，或寄出存摺提款卡（將淪為詐欺洗錢人頭戶）。",
      steps: [
        "立刻掛斷，改撥「原本手機通訊錄裡的舊號碼」向親友本人查證。",
        "凡求職／貸款要求寄出提款卡、存摺或先儲值解鎖任務，100% 是詐騙。",
        "切勿在未經二次確認前轉帳至陌生帳戶。",
      ],
    },
  ];

  // Same patterns as the last rules in backend/ocr_engine.py; tests/test_text_scam_coverage.py checks both.
  const EXTRA_PAIRS = [
    ["TW165-URG-03", /((?:手機|電話).{0,4}(?:摔壞|壞了|壞掉|掉了|不見|進水|送修)|(?:換|新)的?(?:手機|號碼|門號|電話|LINE)|門號換)/i, /((?:轉|匯|借|墊).{0,6}(?:\d[\d,]*|[一二兩三四五六七八九十百]+)[千萬元塊])/i],
    ["TW165-URG-03", /(遊戲點數|點數卡|禮物卡|MyCard|GASH|iTunes)/i, /((?:拍|傳|回傳|報|唸).{0,8}(?:序號|密碼)|(?:序號|密碼).{0,8}(?:拍給|傳給|傳過來|給我|回傳|報給|唸給))/i],
    ["TW165-ATM-04", /((?:錯誤|疏失|誤設).{0,16}(?:分期|扣款)|(?:分期|扣款).{0,8}(?:錯誤|誤設))/i, /(ATM|網銀|網路銀行|提款機)/i],
    ["TW165-URG-03", /((?:寶貝|親愛的|軍醫|聯合國|敘利亞|戰地|無國界|(?:禮物|包裹).{0,2}給你).*(?:海關|清關|快遞|放行))/i, /((?:先|需要|幫我).{0,4}(?:繳|付|匯|轉|儲值|支付).{0,8}(?:保證金|押金|訂金|定金|手續費|稅金|關稅|清關費|材料費|保險費|代辦費|開辦費|認證金))/i],
    ["TW165-GOV-02", /((?:健保卡|身分證|證件|個資|帳戶).{0,6}(?:盜用|冒用)|(?:盜用|冒用).{0,6}(?:健保卡|身分證|證件|個資|帳戶))/i, /(轉接|保密|配合調查|(?:不可以|不能|不要|不准).{0,2}告訴)/i],
    ["TW165-URG-03", /((?:在家|居家|家庭|手機|兼職|打字|按讚|點讚).{0,15}(?:賺|日領|現領|日薪|佣金))/i, /(先.{0,4}(?:繳|付|匯|轉|儲值|支付).{0,8}(?:保證金|押金|訂金|定金|手續費|稅金|關稅|清關費|材料費|保險費|代辦費|開辦費|認證金)|(?:保證金|押金|訂金|定金|手續費|稅金|關稅|清關費|材料費|保險費|代辦費|開辦費|認證金).{0,4}先.{0,4}(?:繳|付|匯|轉|儲值|支付))/i],
    ["TW165-URG-03", /(貸款|信貸|紓困|週轉金|撥款)/i, /(先.{0,4}(?:繳|付|匯|轉|儲值|支付).{0,8}(?:保證金|押金|訂金|定金|手續費|稅金|關稅|清關費|材料費|保險費|代辦費|開辦費|認證金))/i],
    ["TW165-URG-03", /(看房|帶看|租屋|套房|房東)/i, /(先.{0,4}(?:繳|付|匯|轉|儲值|支付).{0,8}(?:訂金|定金|押金))/i],
    ["TW165-ATM-04", /((?:驗證碼|認證碼).{0,16}(?:傳給我|告訴我|給我|回傳|唸給|截圖給))/i, null],
  ];

  function levenshtein(a, b) {
    const dp = Array.from({ length: a.length + 1 }, (_, i) => [i]);
    for (let j = 1; j <= b.length; j++) dp[0][j] = j;
    for (let i = 1; i <= a.length; i++) {
      for (let j = 1; j <= b.length; j++) {
        const cost = a[i - 1] === b[j - 1] ? 0 : 1;
        dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
      }
    }
    return dp[a.length][b.length];
  }

  function extractRegLabel(host) {
    const parts = host.split(".").filter((p) => p && p !== "www");
    if (parts.length >= 3 && ["com", "gov", "org", "edu", "net", "co"].includes(parts[parts.length - 2]) && parts[parts.length - 1].length === 2) {
      return parts[parts.length - 3];
    }
    return parts.length >= 2 ? parts[parts.length - 2] : parts[0] || host;
  }

  function extractUrls(rawText) {
    const cleaned = normalizeUrlSource(rawText);
    if (!cleaned) return [];
    const results = [];
    const schemeRe = /https?:\/\/[^\s\u4e00-\u9fff，。！？；：「」【】（）"'<>]+/gi;
    const spans = [];
    let m;
    while ((m = schemeRe.exec(cleaned)) !== null) {
      const u = m[0].replace(/[.,;:!?)\]}'"]+$/, "");
      if (u) {
        results.push(u);
        spans.push([m.index, m.index + m[0].length]);
      }
    }
    const bareRe = /(?:[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\.)+(?:[a-zA-Z]{2,16}|xn--[a-zA-Z0-9]+)(?::\d{2,5})?(?:\/[^\s\u4e00-\u9fff，。！？；：「」【】（）"'<>]*)?/gi;
    while ((m = bareRe.exec(cleaned)) !== null) {
      const s = m.index;
      const e = s + m[0].length;
      if (s > 0 && /[A-Za-z0-9@_/]/.test(cleaned[s - 1])) continue;
      if (spans.some(([os, oe]) => !(e <= os || s >= oe))) continue;
      const u = m[0].replace(/[.,;:!?)\]}'"]+$/, "");
      const hasPath = u.includes("/");
      const hostPart = u.split("/")[0].split(":")[0].toLowerCase();
      const tld = hostPart.split(".").pop();
      if (!hasPath && NON_DOMAIN_EXT.has(tld)) continue;
      results.push(u);
    }
    return [...new Set(results)];
  }

  function inspectUrls(urls) {
    let maxRisk = 0;
    const findings = [];
    for (const raw of urls) {
      const norm = /^https?:\/\//i.test(raw) ? raw : "http://" + raw;
      let parsed;
      try {
        parsed = new URL(norm);
      } catch {
        continue;
      }
      const hasAtSpoof = Boolean(parsed.username || raw.split("://").pop().split("/")[0].includes("@"));
      const host = (parsed.hostname || "").toLowerCase().replace(/^www\./, "");
      if (!host) continue;

      if (!hasAtSpoof && OFFICIAL_DOMAINS.some((d) => host === d || host.endsWith("." + d))) {
        findings.push({ url: raw, host, risk: 0, reason: "官方白名單網域" });
        continue;
      }
      let risk = 0;
      const reasons = [];
      if (hasAtSpoof) {
        risk += 72;
        reasons.push("含 '@' 帳號偽裝跳轉惡意主機");
      }
      if (/^http:\/\//i.test(raw)) {
        risk += 18;
        reasons.push("未加密 HTTP 連線");
      }
      const hasRiskyTld = RISKY_TLDS.some((t) => host.endsWith(t));
      if (hasRiskyTld) {
        risk += 34;
        reasons.push("高風險免洗頂級網域");
      }
      if (["reurl.cc", "bit.ly", "tinyurl.com", "pse.is", "cutt.ly", "t.co"].some((sd) => host === sd || host.endsWith("." + sd))) {
        risk += 30;
        reasons.push("短網址遮蔽真實去向");
      }
      const hostNoTld = host.includes(".") ? host.slice(0, host.lastIndexOf(".")) : host;
      const tokens = hostNoTld.split(/[-.]/).filter((t) => t && t !== "www");
      const spoofHits = DISTINCTIVE_BRANDS.filter((b) => hostNoTld.includes(b));
      for (const tk of tokens) {
        if (TOKEN_BRANDS.has(tk)) {
          if (!GENERIC_TOKENS.has(tk) || tokens.length >= 2 || hasRiskyTld || hasAtSpoof) {
            spoofHits.push(tk);
          }
        }
      }
      if (spoofHits.length > 0) {
        risk += 36;
        reasons.push(`疑似仿冒知名品牌關鍵字 (${spoofHits[0]})`);
        if (tokens.some((t) => ["secure", "security", "verify", "login", "auth", "pay", "bill", "check", "update", "vip", "claim", "track"].includes(t))) {
          risk += 24;
          reasons.push("偽冒品牌結合釣魚誘導字詞");
        }
      }
      const regLabel = extractRegLabel(host);
      for (const d of OFFICIAL_DOMAINS) {
        const base = extractRegLabel(d);
        if (base.length >= 5 && regLabel !== base && Math.abs(regLabel.length - base.length) <= 2 && levenshtein(regLabel, base) <= 2) {
          risk += 38;
          reasons.push(`疑似拼寫仿冒正版網域 (${d})`);
          break;
        }
      }
      risk = Math.min(100, risk);
      maxRisk = Math.max(maxRisk, risk);
      findings.push({ url: raw, host, risk, reason: reasons.join("、") || "未知外部網域" });
    }
    return { maxRisk, findings };
  }

  function analyzeTextOffline(text) {
    const t0 = performance.now();
    const rawTrimmed = (text || "").trim();
    const urls = extractUrls(rawTrimmed);
    const urlInfo = inspectUrls(urls);
    const cleaned = normalizeScamText(rawTrimmed);

    const isAdvisory = /(反詐騙宣導|防詐提醒|防詐小叮嚀|防詐宣導|反詐宣導|切勿輕信|絕不會要求|不會以簡訊要求|不會要求.*轉帳|請撥打165|反詐騙專線查證|不聽不信不轉帳|(?:不要|請勿|切勿)(?:依照|聽從|聽信)陌生人)/i.test(cleaned);
    const hasBankAcct = /(?<!\d)\d{10,16}(?!\d)/.test(cleaned);

    let textScore = 0;
    let matchedPb = null;

    for (const rule of INTENT_PAIRS) {
      const extraHit = EXTRA_PAIRS.some(([id, a, b]) => id === rule.id && a.test(cleaned) && (!b || b.test(cleaned)));
      if (extraHit || (rule.a.test(cleaned) && rule.b.test(cleaned))) {
        if (rule.score > textScore) {
          textScore = rule.score;
          matchedPb = rule;
        }
      }
    }
    if (hasBankAcct && textScore > 0) textScore = Math.min(98, textScore + 12);
    if (isAdvisory && urlInfo.maxRisk < 30 && !hasBankAcct) {
      textScore = 0;
      matchedPb = null;
    }

    const pt = textScore / 100;
    const pu = urlInfo.maxRisk / 100;
    let prob = 1 - (1 - 0.95 * pt) * (urlInfo.maxRisk > 0 ? 1 - 0.92 * pu : 1);
    if (pt >= 0.45 && pu >= 0.45) prob = Math.min(0.99, prob + 0.08);
    const finalScore = +(prob * 100).toFixed(1);

    if (!matchedPb && urlInfo.maxRisk >= 50) {
      matchedPb = INTENT_PAIRS[3];
    }

    const level = finalScore >= 75 ? "CRITICAL" : finalScore >= 50 ? "HIGH" : finalScore >= 25 ? "MEDIUM" : "LOW";
    const headline =
      level === "CRITICAL" || level === "HIGH"
        ? `高風險詐騙警示！疑似【${matchedPb ? matchedPb.name : "釣魚網站／詐騙訊息"}】`
        : level === "MEDIUM"
        ? "偵測到部分可疑特徵，請先透過官方管道查證"
        : "目前未發現高風險詐騙話術或釣魚網址";

    const steps = matchedPb
      ? matchedPb.steps
      : ["切勿點擊陌生網址或提供銀行帳密／簡訊 OTP 驗證碼。", "如有任何疑慮，請直接撥打 165 反詐騙專線查證。"];

    const report165 =
      `【ScamShield Edge 手機離線鑑識摘要】\n` +
      `風險評分：${finalScore}/100 (${level})\n` +
      `疑似類型：${matchedPb ? matchedPb.name : "未命中高風險劇本"}\n` +
      `偵測網址：${urls.length ? urls.join(", ") : "無"}\n` +
      `原始文字摘錄：${rawTrimmed.slice(0, 120)}`;

    return {
      mode: "mobile_offline",
      final_risk_score_100: finalScore,
      risk_level: level,
      headline_zh: headline,
      text_risk_100: textScore,
      url_risk_100: urls.length ? urlInfo.maxRisk : null,
      urls_found: urlInfo.findings,
      playbook_name_zh: matchedPb ? matchedPb.name : "未命中高風險詐騙劇本",
      stage_zh: matchedPb ? matchedPb.stage : "正常訊息",
      next_move_zh: matchedPb ? matchedPb.next : "未偵測到後續誘導模式",
      steps_zh: steps,
      report_165: report165,
      latency_ms: +(performance.now() - t0).toFixed(2),
    };
  }

  async function analyzeImageOffline(file) {
    const t0 = performance.now();
    const img = await new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file);
      const el = new Image();
      el.onload = () => {
        URL.revokeObjectURL(url);
        resolve(el);
      };
      el.onerror = reject;
      el.src = url;
    });

    const S = 256;
    const c1 = document.createElement("canvas");
    c1.width = S;
    c1.height = S;
    const ctx1 = c1.getContext("2d");
    ctx1.drawImage(img, 0, 0, S, S);
    const d1 = ctx1.getImageData(0, 0, S, S).data;

    const jpgUrl = c1.toDataURL("image/jpeg", 0.85);
    const img2 = await new Promise((resolve) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.src = jpgUrl;
    });
    const c2 = document.createElement("canvas");
    c2.width = S;
    c2.height = S;
    const ctx2 = c2.getContext("2d");
    ctx2.drawImage(img2, 0, 0, S, S);
    const d2 = ctx2.getImageData(0, 0, S, S).data;

    let elaSum = 0;
    let cSharp = 0, bSharp = 0, cCnt = 0, bCnt = 0;
    for (let y = 1; y < S - 1; y++) {
      for (let x = 1; x < S - 1; x++) {
        const i = (y * S + x) * 4;
        elaSum += Math.abs(d1[i] - d2[i]) + Math.abs(d1[i + 1] - d2[i + 1]) + Math.abs(d1[i + 2] - d2[i + 2]);
        const g = 0.299 * d1[i] + 0.587 * d1[i + 1] + 0.114 * d1[i + 2];
        const gx = Math.abs(g - (0.299 * d1[i - 4] + 0.587 * d1[i - 3] + 0.114 * d1[i - 2]));
        const gy = Math.abs(g - (0.299 * d1[i - S * 4] + 0.587 * d1[i - S * 4 + 1] + 0.114 * d1[i - S * 4 + 2]));
        const edge = gx + gy;
        if (x >= 64 && x < 192 && y >= 64 && y < 192) {
          cSharp += edge;
          cCnt++;
        } else {
          bSharp += edge;
          bCnt++;
        }
      }
    }
    const elaMean = elaSum / (S * S * 3 * 255);
    const sharpRatio = (cSharp / Math.max(1, cCnt)) / Math.max(0.5, bSharp / Math.max(1, bCnt));

    let sigScore = 12;
    if (sharpRatio > 2.6 || sharpRatio < 0.42) sigScore += 28;
    if (elaMean < 0.008) sigScore += 22;
    sigScore = Math.min(78, Math.round(sigScore));

    return {
      signal_risk_100: sigScore,
      ela_mean: +elaMean.toFixed(4),
      sharpness_ratio: +sharpRatio.toFixed(2),
      latency_ms: +(performance.now() - t0).toFixed(1),
    };
  }

  return { analyzeTextOffline, analyzeImageOffline, normalizeScamText, extractUrls, inspectUrls };
})();
