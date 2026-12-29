"""Generate Competition-Ready Submission Package for 2027 智慧創新大賞 (Best AI Awards).

Backed by 1,800 commercial-grade stress-test inferences across all 3 modalities:
- Vision (1,400 GPU inferences): 1,000 disjoint faces (ROC-AUC 0.9118, zero VRAM leak) + 200 LINE q65 + 200 INT8
- Audio (200 real clips): YouTube human vs ElevenLabs/Polly/Kokoro/Hume AI (89.5% Acc, ROC-AUC 0.8873, 175.8 ms)
- Taiwan Text & URL (200 adversarial cases): 100 scams vs 100 hard-negative bank/gov/165 notices (100% Acc, 0% FPR)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from fpdf import FPDF

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"
CHARTS_DIR = ROOT / "docs" / "charts"
SUBMISSION_DIR = ROOT / "submission"
SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

NAVY = RGBColor(0x0F, 0x29, 0x42)
ACCENT = RGBColor(0x02, 0x84, 0xC7)
DARK = RGBColor(0x1E, 0x29, 0x3B)
MUTED = RGBColor(0x47, 0x55, 0x69)


def _set_cell_bg(cell, hex_color: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    tcPr.append(shd)


def _set_cell_margins(cell, top: int = 50, bottom: int = 50, left: int = 80, right: int = 80) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_table_borders(table, color: str = "CBD5E1") -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="0F2942"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def _style_run(run, font_name: str = "Microsoft JhengHei", size_pt: float = 9.5, bold: bool = False, color: RGBColor = DARK) -> None:
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.font.color.rgb = color


def _add_section_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="2" w:color="0284C7"/></w:pBdr>'
    )
    pPr.append(pBdr)
    r = p.add_run(text)
    _style_run(r, size_pt=11.8, bold=True, color=NAVY)


def _add_body(doc: Document, text: str, bold_prefix: str = "", space_after: float = 3.5) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.2
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        _style_run(r0, size_pt=9.4, bold=True, color=NAVY)
    r = p.add_run(text)
    _style_run(r, size_pt=9.4, bold=False, color=DARK)


def _add_bullet(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.45)
    p.paragraph_format.first_line_indent = Cm(-0.3)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.6)
    p.paragraph_format.line_spacing = 1.16
    r_dot = p.add_run("▸ ")
    _style_run(r_dot, size_pt=9.0, bold=True, color=ACCENT)
    r_lead = p.add_run(lead)
    _style_run(r_lead, size_pt=9.3, bold=True, color=NAVY)
    r_txt = p.add_run(text)
    _style_run(r_txt, size_pt=9.3, bold=False, color=DARK)


def _add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], col_widths_cm: list[float]) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl)

    hdr_row = tbl.rows[0]
    hdr_trPr = hdr_row._tr.get_or_add_trPr()
    hdr_trPr.append(parse_xml(f"<w:tblHeader {nsdecls('w')}/>"))
    hdr_trPr.append(parse_xml(f"<w:cantSplit {nsdecls('w')}/>"))
    for idx, h_text in enumerate(headers):
        hdr_row.cells[idx].width = Cm(col_widths_cm[idx])
        _set_cell_bg(hdr_row.cells[idx], "0F2942")
        _set_cell_margins(hdr_row.cells[idx], top=50, bottom=50, left=65, right=65)
        p = hdr_row.cells[idx].paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h_text)
        _style_run(r, size_pt=8.4, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    for r_idx, r_data in enumerate(rows):
        row = tbl.rows[r_idx + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f"<w:cantSplit {nsdecls('w')}/>"))
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(r_data):
            row.cells[c_idx].width = Cm(col_widths_cm[c_idx])
            _set_cell_bg(row.cells[c_idx], bg)
            _set_cell_margins(row.cells[c_idx], top=44, bottom=44, left=65, right=65)
            p = row.cells[c_idx].paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.1
            r = p.add_run(val)
            _style_run(r, size_pt=8.3, bold=(c_idx == 0), color=DARK)


def _add_figure(doc: Document, img_path: Path, caption: str, width_cm: float = 16.4) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(3)
    p_img.paragraph_format.space_after = Pt(1.5)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(4)
    r = p_cap.add_run(caption)
    _style_run(r, size_pt=8.0, bold=False, color=MUTED)


def _add_page_number_footer(doc: Document) -> None:
    footer = doc.sections[0].footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r1 = p.add_run("2027 智慧創新大賞（Best AI Awards）國內學生組・AI 應用類｜ScamShield Edge 作品說明書   第 ")
    _style_run(r1, size_pt=7.8, color=MUTED)
    p._p.append(parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w")))
    r2 = p.add_run(" 頁")
    _style_run(r2, size_pt=7.8, color=MUTED)


def build_word_spec(v1000: dict, aud200: dict, txt200: dict, github_url: str) -> Path:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.3)
    sec.bottom_margin = Cm(1.3)
    sec.left_margin = Cm(1.6)
    sec.right_margin = Cm(1.6)
    _add_page_number_footer(doc)

    e2e = v1000["e2e_1000_fp16"]
    line = v1000["line_jpeg_q65_200"]
    int8 = v1000["int8_200"]
    aud = aud200["direct_metrics"]

    # ---- TITLE BANNER ----
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = banner.rows[0].cells[0]
    cell.width = Cm(17.8)
    _set_cell_bg(cell, "0F2942")
    _set_cell_margins(cell, top=105, bottom=105, left=150, right=150)

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_after = Pt(2)
    _style_run(p0.add_run("2027 智慧創新大賞（Best AI Awards）｜國內學生組・AI 應用類｜作品說明書"), size_pt=8.4, bold=True, color=RGBColor(0x7D, 0xD3, 0xFC))

    p1 = cell.add_paragraph()
    p1.paragraph_format.space_before = Pt(0)
    p1.paragraph_format.space_after = Pt(3)
    _style_run(p1.add_run("ScamShield Edge：離線輕量化多模態反詐騙與 Agentic AI 自主查證系統"), size_pt=14.2, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    p2 = cell.add_paragraph()
    p2.paragraph_format.space_before = Pt(0)
    p2.paragraph_format.space_after = Pt(0)
    _style_run(
        p2.add_run(
            f"1,800 次實機壓測驗證｜RTX 3050 4GB 離線常駐僅 701 MB VRAM（千次零洩漏）｜開源：{github_url}"
        ),
        size_pt=8.2,
        color=RGBColor(0xE2, 0xE8, 0xF0),
    )

    # ---- SECTION 1 ----
    _add_section_heading(doc, "一、創意發想背景及概述")
    _add_body(
        doc,
        "台灣近年面臨高度組織化與 AI 化的複合式詐騙威脅：內政部 165 反詐騙統計顯示，假投資飆股、假檢警監管帳戶與 AI 換臉／變聲假親友案件持續攀升，單日財損動輒數億元。過去防詐工具僅能比對黑名單電話，無法應對詐騙集團同時結合 Deepfake 視訊換臉、AI 語音克隆與免洗釣魚網域發動的跨模態攻擊。",
    )
    _add_body(
        doc,
        "現有商用 AI 檢測方案存在兩大落地痛點：(1) 隱私外洩風險——要求民眾與金融機構將私密視訊、通話錄音與銀行對話截圖上傳至第三方雲端 API，難以通過金融資安合規審查；(2) 高額推論費與網路依賴——每筆多模態雲端呼叫皆需計費，離線即癱瘓。為此，本作品打造 ScamShield Edge：專為一般消費級筆電（RTX 3050 4 GB VRAM）設計的 100% 離線輕量化多模態反詐騙產品，結合 ONNX 量化推論與 Agentic AI 自主查證代理，並通過 1,800 次三模態商業級實戰壓力測試。",
    )

    # ---- SECTION 2 ----
    _add_section_heading(doc, "二、作品功能簡介及特色")
    _add_bullet(doc, "三大離線多模態鑑識引擎：", "同步支援「視訊／照片 Deepfake 偵測」、「AI 語音克隆防偽偵測」與「繁體中文 LINE／簡訊截圖 OCR 解析」，所有影音與截圖 100% 留存地端推論，零雲端上傳。")
    _add_bullet(doc, "Agentic AI 自主查證與動態派工（Plan → Act → Observe → Reflect → Verdict）：", "代理大腦依素材動態排程 7 項鑑識工具；OCR 抽出網址時自主加派拼寫仿冒（Typo-squatting）網域鑑識器，雙模型出現分歧時自動啟動保守覆核，全程輸出結構化推理軌跡。")
    _add_bullet(doc, "台灣 165 六大劇本知識庫與一鍵通報：", "精準對應假投資、假檢警、假親友 AI 變臉、解除分期與釣魚簡訊等本土劇本，直接拆解攻擊階段、推演詐騙下一步，並產出長輩三秒看懂的防禦清單與可複製 165 報案摘要。")
    _add_bullet(doc, "商業級原生桌面軟體與極致易用性：", "打包為獨立 Windows 桌面軟體 ScamShieldEdge.exe（採用系統內建 Edge WebView2，無黑框、免裝 Python），啟動自動偵測顯卡或降級純 CPU 模式，支援全域 Ctrl+V 直接貼上截圖、長輩極簡／專業鑑識模式切換、歷史紀錄 CSV 匯出與隱私保護型 JSONL 稽核日誌。")

    # ---- SECTION 3 ----
    _add_section_heading(doc, "三、開發工具與技術（技術獨特性、差異化與 1,800 次實測驗證）")
    _add_body(
        doc,
        "系統採 Python (FastAPI) + ONNX Runtime DirectML + OpenCV YuNet + RapidOCR 精簡架構，免裝 3 GB CUDA Toolkit，跨廠牌 Windows 筆電皆可啟用 GPU 硬體加速。透過大規模實戰消融品管，本作品完成四項關鍵技術突破：",
    )
    _add_bullet(doc, "突破 1｜DirectML 跨精度量化實證：", "於 RTX 3050 實測 CommunityForensics ViT-Small (CVPR 2025) 與 DeepFakeDetector-v2：FP16 使體積減半（-50%）、顯存降 55%、延遲由 CPU 233.1 ms 壓至 20.2 ms（加速 11.6×、49.6 FPS）；INT8 壓縮 75%（83.3 MB）仍保持 ROC-AUC 0.905。")
    _add_bullet(doc, "突破 2｜雙模態上游缺陷實證校準（消融實驗跳躍式提升）：", "大規模實測揭露兩項開源上游缺陷並成功校準：(a) 修正視覺模型標籤索引反轉與小圖過裁切，於 1,000 張不重複人臉達成 ROC-AUC 0.9118、Precision 91.2%、千次連續推論顯存漂移 -10 MB（零洩漏），且模擬 LINE JPEG q=65 壓縮後 AUC 僅降 0.0126；(b) 對 Wav2Vec2 語音防偽模型進行 5-Fold 交叉驗證 Platt 校準，在 200 段真實 YouTube 人聲 vs 現代 ElevenLabs／Polly／Kokoro／Hume AI 假聲測試中，準確率由 49.0% 躍升至 89.5%（ROC-AUC 0.8873、誤報率僅 9.0%、平均 175.8 ms）。")
    _add_bullet(doc, "突破 3｜結構化「意圖對」解析與防詐宣導抗誤報機制：", "捨棄易誤報的單字關鍵字，設計 10 組台灣詐騙結構化意圖對（誘餌角色＋危險行為）與「官方防詐宣導語境消歧」，在 200 筆高難度對決（100 則真實詐騙變體 vs 100 則真實銀行刷卡通知、.gov.tw 公文、165 宣導與家人對話）中達成 100.0% 準確率與 0.0% 誤報率（0.25 ms／則）。")
    _add_bullet(doc, "突破 4｜Noisy-OR 跨模態複合融合與離線網域鑑定：", "採 Noisy-OR 融合 P = 1 − Π(1 − wᵢpᵢ) 搭配多模態複合加權，避免正常人臉稀釋致命投資話術；離線網域鑑定器結合編輯距離（Levenshtein ≤ 2）、Punycode 同形字與台灣 .gov.tw／銀行白名單，1 ms 精準攔截 cathaybkk-vip.xyz、mvdis-tw.top 等仿冒站。")

    _add_figure(
        doc,
        CHARTS_DIR / "chart_1_quantization_tradeoff.png",
        "圖 1：RTX 3050 4GB 量化壓縮實測對比——FP16 達成 11.6× 加速（20.2 ms）且顯存減少 55%，INT8 體積縮減 74%。",
        width_cm=16.5,
    )

    _add_styled_table(
        doc,
        ["1,800 次商業級實戰壓力測試項目", "樣本數", "準確率", "ROC-AUC", "精確率/召回率", "誤報率", "延遲", "穩定度驗證"],
        [
            ["視覺 Deepfake 端對端 (不重複人臉)", "1,000", f"{e2e['accuracy_pct']}%", f"{e2e['roc_auc']}", f"{e2e['precision_pct']}% / {e2e['recall_pct']}%", f"{e2e['fpr_pct']}%", f"{e2e['avg_latency_ms']} ms", "VRAM -10MB 零洩漏"],
            ["視覺 LINE 壓縮抗干擾 (JPEG q=65)", "200", f"{line['accuracy_pct']}%", f"{line['roc_auc']}", f"{line['precision_pct']}% / {line['recall_pct']}%", f"{line['fpr_pct']}%", f"{line['avg_latency_ms']} ms", "AUC 僅降 0.0126"],
            ["視覺 INT8 極致量化 (83.3 MB)", "200", f"{int8['accuracy_pct']}%", f"{int8['roc_auc']}", f"{int8['precision_pct']}% / {int8['recall_pct']}%", f"{int8['fpr_pct']}%", f"{int8['avg_latency_ms']} ms", "壓縮 75% 高精度"],
            ["語音防偽 (YouTube vs ElevenLabs/AI)", "200", f"{aud['accuracy_pct']}%", f"{aud['roc_auc']}", f"{aud['precision_pct']}% / {aud['recall_pct']}%", f"{aud['fpr_pct']}%", f"{aud200['avg_latency_ms']} ms", "5-Fold Platt 校準"],
            ["台灣話術＋網址 (真詐騙 vs 銀行正版)", "200", f"{txt200['accuracy_pct']}%", "—", f"{txt200['precision_pct']}% / {txt200['recall_pct']}%", f"{txt200['fpr_pct']}%", f"{txt200['avg_latency_ms']} ms", "100 正版零誤報"],
        ],
        [5.3, 1.2, 1.4, 1.4, 2.5, 1.3, 1.8, 2.9],
    )

    _add_figure(
        doc,
        CHARTS_DIR / "chart_2_confusion_and_metrics.png",
        "圖 2：左—1,000 張不重複人臉實測混淆矩陣（AUC 0.9118、千次零顯存洩漏）；右—1,800 次三模態實戰壓測總覽。",
        width_cm=15.8,
    )

    # ---- SECTION 4 ----
    _add_section_heading(doc, "四、使用對象及環境（軟硬體規格與實機資源驗證）")
    _add_styled_table(
        doc,
        ["項目", "實測環境與最低部署需求", "優勢與落地價值"],
        [
            ["目標使用對象", "銀髮族家庭守護、銀行臨櫃行員與數位客服、中小企業財務／資安團隊", "獨立 .exe 點兩下即開，支援 Ctrl+V 貼圖與長輩極簡模式"],
            ["硬體實測載體", "AMD 8C/16T CPU｜16 GB RAM｜NVIDIA RTX 3050 Laptop (4 GB VRAM)", "一般商務與學生筆電即可順跑，免採購昂貴伺服器"],
            ["全系統資源佔用", "視覺雙模型＋語音＋OCR＋Agent 全載入僅佔 701 MB / 4096 MB (17.1%)", "千次連續壓測顯存漂移 -10 MB，保留 > 3.3 GB 顯存"],
            ["軟體執行環境", "Windows 10/11 原生桌面軟體 (.exe / WebView2)｜ONNX DirectML / CPU 自動相容", "免裝 Python 與 CUDA、無獨顯舊筆電自動安全降級不閃退"],
        ],
        [3.0, 7.8, 7.0],
    )

    _add_figure(
        doc,
        CHARTS_DIR / "chart_3_vram_and_agent.png",
        "圖 3：左—RTX 3050 4GB 全系統常駐僅佔 701 MB（17.1%）；右—三大模態實戰品管校準前後準確率躍升消融對比。",
        width_cm=16.0,
    )

    # ---- SECTION 5 ----
    _add_section_heading(doc, "五、產業應用性（價值創造、商業模式與社會效益）")
    _add_body(
        doc,
        "《詐欺犯罪危害防制條例》已明確課予金融、電信與數位平台法定防詐義務。ScamShield Edge 以「零隱私外洩＋零雲端推論費＋1,800 次實測驗證＋一般筆電即部署」精準切入三大高價值商業場景：",
    )
    _add_styled_table(
        doc,
        ["目標市場與客戶", "核心痛點", "具體量化效益與商業模式", "潛在合作夥伴"],
        [
            ["銀行臨櫃與數位客服 (B2B 企業授權)", "行員難辨客戶手機假投資截圖與 AI 變臉視訊；金融資料嚴禁上傳外部雲端", "行員筆電離線安裝即用，1.2 秒產出證據輔助關懷提問攔阻匯款；較雲端多模態 API 年省數百萬推論費", "本國商銀、金控資安中心、財金資訊公司"],
            ["中小企業財會防 BEC 詐騙 (B2B SaaS)", "AI 變聲／變臉假冒主管要求緊急匯款與仿冒供應商釣魚連結釀成鉅損", "輕量端點訂閱（NT$ 199/席/月）搭配稽核日誌，保護財會與採購部門，單次攔截即回收數十年授權費", "台灣中小企業協會、ERP／企業通訊服務商"],
            ["全民與銀髮家庭守護 (B2C / 公部門)", "長輩最易遭假檢警與假親友 AI 變聲詐騙，且不諳操作複雜資安軟體", "免費開源個人版＋一鍵複製 165 通報摘要，大幅提升報案效率並協助警方加速下架人頭戶與釣魚網域", "內政部 165 反詐騙專線、三大電信防詐服務"],
        ],
        [3.3, 4.3, 6.4, 3.8],
    )

    _add_body(
        doc,
        "以中小企業每日檢測 1,000 筆多模態事件估算，雲端視覺＋語音＋LLM API 年費用高達 NT$ 35–60 萬元且伴隨個資合規風險；ScamShield Edge 部署於既有筆電即可達成「邊際推論成本趨近於零」與「資料 100% 留存地端」。模組化劇本設計亦使本系統僅需替換在地知識庫，即可快速複製輸出至日本與東南亞防詐市場。",
        bold_prefix="成本優勢與國際擴充性：",
        space_after=2.5,
    )

    # ---- SECTION 6 ----
    _add_section_heading(doc, "六、結語")
    _add_body(
        doc,
        "ScamShield Edge 以 1,800 次涵蓋真實假臉、LINE 壓縮、現代 ElevenLabs/AI 語音與高混淆台灣正版銀行簡訊的商業級實測證明：「高效能多模態防詐」與「Agentic AI 自主查證」完全能在一般 4 GB 顯卡筆電上 100% 離線實現（701 MB VRAM、零記憶體洩漏）。系統已完成開源發布與可重現驗證，期待藉由 2027 智慧創新大賞與金融、電信及公部門夥伴攜手落地，為台灣打造最輕量且可信賴的終端 AI 防詐護盾。",
        space_after=0,
    )

    out_docx = SUBMISSION_DIR / "ScamShield_Edge_2027智慧創新大賞_作品說明書.docx"
    doc.save(str(out_docx))
    return out_docx


def build_bonus_pdf(v1000: dict, aud200: dict, txt200: dict, github_url: str, hf_url: str) -> Path:
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=13)
    pdf.add_font("msjh", "", r"C:\Windows\Fonts\msjh.ttc")
    pdf.add_font("msjh", "B", r"C:\Windows\Fonts\msjhbd.ttc")

    e2e = v1000["e2e_1000_fp16"]
    line = v1000["line_jpeg_q65_200"]
    int8 = v1000["int8_200"]
    aud = aud200["direct_metrics"]

    # ---- PAGE 1: +2pt Agentic AI & AI Light-Weighting Proof ----
    pdf.add_page()
    pdf.set_fill_color(15, 41, 66)
    pdf.rect(0, 0, 210, 27, "F")
    pdf.set_xy(14, 5.5)
    pdf.set_font("msjh", "B", 13.5)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 8, "2027 智慧創新大賞（Best AI Awards）初賽加分佐證文件", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(14)
    pdf.set_font("msjh", "", 8.4)
    pdf.set_text_color(186, 230, 253)
    pdf.cell(182, 6, "ScamShield Edge（1,800 次實機壓測驗證）｜申請加分項：前瞻技術導入 (+2) + 國際開源鏈結 (+2)")

    pdf.set_xy(14, 33)
    pdf.set_text_color(15, 41, 66)
    pdf.set_font("msjh", "B", 11.5)
    pdf.cell(0, 7, "加分項目一：前瞻技術與載體導入（Agentic AI ＋ AI 輕量化，申請 +2 分）", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(2, 132, 199)
    pdf.line(14, pdf.get_y(), 196, pdf.get_y())
    pdf.ln(2.5)

    pdf.set_text_color(30, 41, 59)
    pdf.set_font("msjh", "B", 9.8)
    pdf.cell(0, 5.5, "1. AI 輕量化與 1,800 次實機穩定度驗證（NVIDIA RTX 3050 Laptop 4 GB VRAM）", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("msjh", "", 8.8)
    pdf.multi_cell(
        0,
        5.0,
        f"• 全面採用 ONNX Runtime DirectML 進行 FP16 / INT8 輕量化部署，免除 3 GB CUDA 環境依賴；全三模態＋Agent 同時常駐僅佔 701 MB / 4096 MB VRAM（17.1%）。\n"
        f"• 1,000 張不重複人臉連續壓力測試：ROC-AUC {e2e['roc_auc']}、Precision {e2e['precision_pct']}%、平均 {e2e['avg_latency_ms']} ms（P95 {e2e['p95_latency_ms']} ms），1,000 次連續推論顯存漂移 {e2e['vram_stability']['drift_mb']} MB（零記憶體洩漏）；模擬 LINE JPEG q=65 壓縮後 AUC 仍達 {line['roc_auc']}；INT8（83.3 MB 壓縮 75%）達 AUC {int8['roc_auc']}。\n"
        f"• 200 段真實人聲 vs 現代 ElevenLabs／Polly／Kokoro／Hume AI 語音測試：經 5-Fold 交叉驗證 Platt 校準後準確率達 {aud['accuracy_pct']}%（ROC-AUC {aud['roc_auc']}、誤報率僅 {aud['fpr_pct']}%、平均 {aud200['avg_latency_ms']} ms）。",
        align="L",
    )
    pdf.ln(2)
    pdf.image(str(CHARTS_DIR / "chart_1_quantization_tradeoff.png"), x=14, w=182)
    pdf.ln(2.5)

    pdf.set_font("msjh", "B", 9.8)
    pdf.cell(0, 5.5, "2. Agentic AI 自主工具呼叫與 200 筆高難度台灣話術抗誤報實測", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("msjh", "", 8.8)
    pdf.multi_cell(
        0,
        5.0,
        f"• 實作動態 Plan -> Act -> Observe -> Reflect -> Verdict 自主代理（backend/agent_orchestrator.py），串接 7 項離線鑑識工具，並以 Noisy-OR 跨模態融合與台灣 165 六大劇本知識庫輸出防禦行動與一鍵報案摘要。\n"
        f"• 200 筆高難度台灣本土對決（100 則真實詐騙變體 vs 100 則銀行消費通知／.gov.tw 公文／165 宣導／家人對話）：達成 {txt200['accuracy_pct']}% 準確率與 {txt200['fpr_pct']}% 誤報率（{txt200['avg_latency_ms']} ms／則）。",
        align="L",
    )
    pdf.ln(2)
    pdf.image(str(CHARTS_DIR / "chart_3_vram_and_agent.png"), x=14, w=182)

    # ---- PAGE 2: +2pt International Open-Source Platform Link Proof ----
    pdf.add_page()
    pdf.set_text_color(15, 41, 66)
    pdf.set_font("msjh", "B", 11.5)
    pdf.cell(0, 7, "加分項目二：國際開源平台鏈結（GitHub / Hugging Face，申請 +2 分）", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(2, 132, 199)
    pdf.line(14, pdf.get_y(), 196, pdf.get_y())
    pdf.ln(3.5)

    pdf.set_text_color(30, 41, 59)
    pdf.set_font("msjh", "", 9.1)
    pdf.multi_cell(
        0,
        5.6,
        f"本作品完整原始碼、1,800 次多模態壓力測試腳本、Platt 校準驗證程式與即時守護控制台皆已公開發布於國際開源平台（MIT License），並深度整合 Hugging Face 國際開源視覺與語音防偽模型生態系：\n\n"
        f"1. 本專案 GitHub 公開開源儲存庫：{github_url}\n"
        f"   • 包含完整商業級後端（backend/，含執行緒安全推論鎖與 JSONL 稽核日誌）、本機即時控制台（frontend/）、雙擊啟動器（啟動_ScamShield.bat）與完整可重現評測腳本（scripts/stress_*.py）。\n\n"
        f"2. Hugging Face 國際開源生態系鏈結：{hf_url}\n"
        f"   • 整合並實證校準 onnx-community/Deep-Fake-Detector-v2-Model-ONNX、onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX（CVPR 2025）、ai8shiro/deepfake-audio-wav2vec2-ONNX、opencv/face_detection_yunet，並以公開資料集 Hemg/deepfake-and-real-images（1,000 張）與 garystafford/deepfake-audio-detection（200 段）完成可重現驗證。",
        align="L",
    )
    pdf.ln(2.5)
    pdf.image(str(CHARTS_DIR / "chart_2_confusion_and_metrics.png"), x=16, w=178)
    pdf.ln(3.5)

    pdf.set_fill_color(241, 245, 249)
    pdf.set_draw_color(148, 163, 184)
    pdf.set_font("msjh", "B", 9.3)
    pdf.cell(0, 7, "可重現驗證指令（評審可於任意 Windows 筆電重現全部 1,800 次實測數據）", border="LTR", fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("msjh", "", 8.6)
    pdf.multi_cell(
        0,
        5.3,
        "1) 抓取公開壓測集：python scripts/fetch_stress_datasets.py\n"
        "2) 視覺 1,400 次壓測（含 LINE 壓縮與零洩漏監控）：python scripts/stress_vision_1000.py\n"
        "3) 語音 200 段真人/AI 實測：python scripts/stress_audio_200.py\n"
        "4) 台灣 200 筆話術網址抗誤報對決：python scripts/stress_text_agent_200.py\n"
        "5) 一鍵啟動本機守護台：雙擊 啟動_ScamShield.bat（或 uvicorn backend.main:app --port 8000）",
        border="LBR",
        fill=True,
        align="L",
    )

    out_pdf = SUBMISSION_DIR / "ScamShield_Edge_2027智慧創新大賞_加分佐證文件.pdf"
    pdf.output(str(out_pdf))
    return out_pdf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--github-url", default="https://github.com/Welie905/scamshield-edge")
    parser.add_argument("--hf-url", default="https://huggingface.co/onnx-community")
    args = parser.parse_args()

    v1000 = json.loads((BENCH_DIR / "stress_vision_1000.json").read_text(encoding="utf-8"))
    aud200 = json.loads((BENCH_DIR / "stress_audio_200.json").read_text(encoding="utf-8"))
    txt200 = json.loads((BENCH_DIR / "stress_text_agent_200.json").read_text(encoding="utf-8"))

    docx_path = build_word_spec(v1000, aud200, txt200, args.github_url)
    pdf_path = build_bonus_pdf(v1000, aud200, txt200, args.github_url, args.hf_url)

    print(f"[OK] Word Spec: {docx_path} ({docx_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"[OK] Bonus PDF: {pdf_path} ({pdf_path.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
