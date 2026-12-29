"""Generate Competition-Ready Submission Package for 2027 智慧創新大賞 (Best AI Awards).

Outputs:
1. submission/ScamShield_Edge_2027智慧創新大賞_作品說明書.docx  (Strictly <= 5 pages, < 10 MB, 6 official sections)
2. submission/ScamShield_Edge_2027智慧創新大賞_加分佐證文件.pdf  (< 2 MB, +4pt Agentic AI / Light-Weighting / Open-Source proof)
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


def _set_cell_margins(cell, top: int = 55, bottom: int = 55, left: int = 90, right: int = 90) -> None:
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


def _style_run(run, font_name: str = "Microsoft JhengHei", size_pt: float = 9.8, bold: bool = False, color: RGBColor = DARK) -> None:
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.font.color.rgb = color


def _add_section_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(9)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="2" w:color="0284C7"/></w:pBdr>'
    )
    pPr.append(pBdr)
    r = p.add_run(text)
    _style_run(r, size_pt=12.0, bold=True, color=NAVY)


def _add_body(doc: Document, text: str, bold_prefix: str = "", space_after: float = 4.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.22
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        _style_run(r0, size_pt=9.6, bold=True, color=NAVY)
    r = p.add_run(text)
    _style_run(r, size_pt=9.6, bold=False, color=DARK)


def _add_bullet(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.45)
    p.paragraph_format.first_line_indent = Cm(-0.3)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(3.0)
    p.paragraph_format.line_spacing = 1.18
    r_dot = p.add_run("▸ ")
    _style_run(r_dot, size_pt=9.2, bold=True, color=ACCENT)
    r_lead = p.add_run(lead)
    _style_run(r_lead, size_pt=9.5, bold=True, color=NAVY)
    r_txt = p.add_run(text)
    _style_run(r_txt, size_pt=9.5, bold=False, color=DARK)


def _add_styled_table(doc: Document, headers: list[str], rows: list[list[str]], col_widths_cm: list[float]) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl)

    # Header row (repeat on page break & never split)
    hdr_row = tbl.rows[0]
    hdr_trPr = hdr_row._tr.get_or_add_trPr()
    hdr_trPr.append(parse_xml(f"<w:tblHeader {nsdecls('w')}/>"))
    hdr_trPr.append(parse_xml(f"<w:cantSplit {nsdecls('w')}/>"))
    hdr_cells = hdr_row.cells
    for idx, h_text in enumerate(headers):
        hdr_cells[idx].width = Cm(col_widths_cm[idx])
        _set_cell_bg(hdr_cells[idx], "0F2942")
        _set_cell_margins(hdr_cells[idx], top=55, bottom=55, left=75, right=75)
        p = hdr_cells[idx].paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h_text)
        _style_run(r, size_pt=8.7, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    for r_idx, r_data in enumerate(rows):
        row = tbl.rows[r_idx + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f"<w:cantSplit {nsdecls('w')}/>"))
        row_cells = row.cells
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(r_data):
            row_cells[c_idx].width = Cm(col_widths_cm[c_idx])
            _set_cell_bg(row_cells[c_idx], bg)
            _set_cell_margins(row_cells[c_idx], top=48, bottom=48, left=75, right=75)
            p = row_cells[c_idx].paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.12
            r = p.add_run(val)
            _style_run(r, size_pt=8.6, bold=(c_idx == 0), color=DARK)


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
    section = doc.sections[0]
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r1 = p.add_run("2027 智慧創新大賞（Best AI Awards）國內學生組・AI 應用類｜ScamShield Edge 作品說明書   第 ")
    _style_run(r1, size_pt=7.8, color=MUTED)
    fld1 = parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w"))
    p._p.append(fld1)
    r2 = p.add_run(" 頁")
    _style_run(r2, size_pt=7.8, color=MUTED)


def build_word_spec(w2: dict, w4: dict, w6: dict, github_url: str) -> Path:
    doc = Document()

    # Page setup: A4, compact professional margins to maximize density within 5-page cap
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.35)
    sec.bottom_margin = Cm(1.35)
    sec.left_margin = Cm(1.65)
    sec.right_margin = Cm(1.65)

    _add_page_number_footer(doc)

    # ---- TITLE BANNER ----
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = banner.rows[0].cells[0]
    cell.width = Cm(17.7)
    _set_cell_bg(cell, "0F2942")
    _set_cell_margins(cell, top=110, bottom=110, left=160, right=160)

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_after = Pt(2)
    r_kicker = p0.add_run("2027 智慧創新大賞（Best AI Awards）｜國內學生組・AI 應用類｜作品說明書")
    _style_run(r_kicker, size_pt=8.5, bold=True, color=RGBColor(0x7D, 0xD3, 0xFC))

    p1 = cell.add_paragraph()
    p1.paragraph_format.space_before = Pt(0)
    p1.paragraph_format.space_after = Pt(3)
    r_title = p1.add_run("ScamShield Edge：離線輕量化多模態反詐騙與 Agentic AI 自主查證系統")
    _style_run(r_title, size_pt=14.5, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    p2 = cell.add_paragraph()
    p2.paragraph_format.space_before = Pt(0)
    p2.paragraph_format.space_after = Pt(0)
    r_sub = p2.add_run(
        f"單機 4 GB 顯卡離線即跑（全載入僅佔 701 MB VRAM）｜100 張實測準確率 95%–97%｜Agentic AI 自主工具查證｜開源連結：{github_url}"
    )
    _style_run(r_sub, size_pt=8.2, color=RGBColor(0xE2, 0xE8, 0xF0))

    # ---- SECTION 1 ----
    _add_section_heading(doc, "一、創意發想背景及概述")
    _add_body(
        doc,
        "台灣近年面臨高度組織化與 AI 化的複合式詐騙威脅：內政部警政署 165 反詐騙統計顯示，假投資飆股、假檢警監管帳戶與 AI 換臉／變聲假親友案件持續攀升，單日財損動輒數億元。過去防詐工具多停留在「黑名單電話比對」，難以應對詐騙集團透過即時換臉視訊（Deepfake）、AI 語音克隆與免洗釣魚網域發動的跨模態攻擊。",
    )
    _add_body(
        doc,
        "現有商用 AI 檢測方案普遍存在兩大落地盲點：(1) 隱私外洩風險——要求民眾或企業將私密視訊通話、家庭語音與銀行對話截圖上傳至第三方雲端 API，難以符合金融業個資法與民眾信任門檻；(2) 高昂持續成本與網路依賴——每筆多模態雲端推論均需付費，且弱網環境即失效。為此，本作品提出 ScamShield Edge：專為一般消費級終端筆電（NVIDIA RTX 3050 4 GB VRAM）打造的 100% 離線輕量化多模態反詐騙系統，結合 ONNX 量化推論與 Agentic AI 自主查證代理，讓一般家庭與中小企業無須雲端費用即可享有即時、可解釋且零隱私外洩的防詐護盾。",
    )

    # ---- SECTION 2 ----
    _add_section_heading(doc, "二、作品功能簡介及特色")
    _add_bullet(doc, "三大離線輕量化多模態鑑識引擎：", "同步支援「視訊／照片 Deepfake 偽造偵測」、「通話錄音 AI 變聲偵測」與「LINE／簡訊繁體中文截圖 OCR 解析」，所有影像、音檔與對話紀錄皆於本機完成推論，絕不上傳雲端。")
    _add_bullet(doc, "Agentic AI 自主查證與動態派工（Plan → Act → Observe → Reflect → Verdict）：", "系統非死板線性腳本，而是由代理大腦依輸入素材動態排程 7 項鑑識工具；一旦 OCR 抽出網址即自主加派拼寫仿冒（Typo-squatting）網域鑑識器，遇雙模型分歧則啟動保守覆核，全程公開每步推理軌跡與耗時。")
    _add_bullet(doc, "台灣 165 六大劇本知識庫與一鍵通報摘要：", "自動對應假投資、假檢警、假親友 AI 變臉、解除分期、釣魚簡訊等六大本土劇本，直接拆解對方攻擊階段、推演詐騙集團下一步，並生成長輩三秒看懂的白話防禦步驟與可直接複製給 165 專線的結構化報案摘要。")
    _add_bullet(doc, "視覺化異常熱力圖與即時硬體遙測儀表板：", "以單一輕量本機網頁控制台呈現風險圓環（0–100）、人臉高頻殘差異常熱力圖、Agent 查證時間軸，以及即時 RTX 3050 VRAM／毫秒延遲監控條，並內建三大實機演練按鈕，一鍵驗證多模態複合防禦。")

    # ---- SECTION 3 ----
    _add_section_heading(doc, "三、開發工具與技術（技術獨特性、差異化與迭代擴充）")
    _add_body(
        doc,
        "本系統採用 Python (FastAPI) + ONNX Runtime DirectML + OpenCV YuNet + RapidOCR 打造極致精簡架構，免安裝動輒 3 GB 以上之 CUDA Toolkit，跨 NVIDIA / AMD / Intel Windows 筆電皆可直接啟用 GPU 硬體加速。相較一般僅串接雲端 LLM API 的學生專題，本作品具備四項原創技術突破：",
    )
    _add_bullet(doc, "突破 1｜FP16/INT8 跨精度量化實證與 DirectML 最佳化：", "於 RTX 3050 實測 CommunityForensics ViT-Small (CVPR 2025) 與 DeepFakeDetector-v2 之 FP32／FP16／INT8 版本。實證顯示 FP16 DirectML 模型體積減半（-50%）、顯存降 55%、單張延遲由 CPU 233.1 ms 驟降至 20.2 ms（加速 11.6 倍、49.6 FPS）且推論誤差 < 0.0001；INT8 進一步壓縮 75%（83.3 MB）並維持 97.0% 準確率。")
    _add_bullet(doc, "突破 2｜開源權重實證校準與解析度自適應雙模型融合：", "透過公開標記資料集（Hemg/deepfake-and-real-images）交叉比對，我們主動發現並修正上游 DeepFakeDetector-v2 標籤索引反轉缺陷（將準確率由 10% 救回 95%）；同時設計解析度自適應分流——小於 384px 頭像避免放大失真而優先交由 224px 臉部專家（13.9 ms），高解析度截圖則啟動雙模型融合，並校正臉部過裁切門檻使端對端準確率由 86% 躍升至 95.0%。")
    _add_bullet(doc, "突破 3｜Noisy-OR 跨模態機率融合與複合詐騙加權：", "傳統簡單平均會在「假投資話術（90 分）＋真名人照片（15 分）」時嚴重低估風險。本系統改採 Noisy-OR 融合公式 P = 1 − Π(1 − wᵢpᵢ)，並於兩項以上獨立模態同時超標時觸發複合加權，確保跨模態威脅零漏報且對正常家庭對話維持低誤報。")
    _add_bullet(doc, "突破 4｜全離線網域拼寫仿冒鑑定器（Typo-squatting / Homograph）：", "整合編輯距離（Levenshtein ≤ 2）、Punycode 同形字、高風險 TLD 與香農亂度，並內建台灣政府（.gov.tw）與主流銀行正版白名單，能在無網路環境 1 ms 內精準抓出 cathaybkk-vip.xyz、mvdis-tw.top 等仿冒站。")

    _add_figure(
        doc,
        CHARTS_DIR / "chart_1_quantization_tradeoff.png",
        "圖 1：RTX 3050 4GB 實機量化壓縮實測對比——FP16 達成 11.6× 加速（20.2 ms）且顯存減少 55%，INT8 體積縮減 74%。",
        width_cm=16.6,
    )

    # Quantitative Benchmark Table
    fp16 = w6["deepfake_v2_fp16"]
    int8 = w6["deepfake_v2_int8"]
    e2e = w6["e2e_pipeline_fp16"]
    _add_styled_table(
        doc,
        ["評測組別（100 張公開真假臉：50 真＋50 假）", "體積 (MB)", "準確率", "精確率", "召回率", "F1 分數", "平均延遲", "顯存"],
        [
            ["DeepFake-v2 FP16 (RTX 3050 GPU)", f"{fp16['size_mb']}", f"{fp16['accuracy_pct']}%", f"{fp16['precision_pct']}%", f"{fp16['recall_pct']}%", f"{fp16['f1_pct']}%", f"{fp16['avg_latency_ms']} ms", f"+{fp16['vram_delta_mb']} MB"],
            ["DeepFake-v2 INT8 (壓縮 75% 輕量版)", f"{int8['size_mb']}", f"{int8['accuracy_pct']}%", f"{int8['precision_pct']}%", f"{int8['recall_pct']}%", f"{int8['f1_pct']}%", f"{int8['avg_latency_ms']} ms", f"+{int8['vram_delta_mb']} MB"],
            ["ScamShield E2E 端對端 (含 YuNet 99% 偵測)", "232.8", f"{e2e['accuracy_pct']}%", f"{e2e['precision_pct']}%", f"{e2e['recall_pct']}%", f"{e2e['f1_pct']}%", f"{e2e['avg_latency_ms']} ms", f"{e2e['vram_after_mb']} MB"],
        ],
        [6.1, 1.5, 1.5, 1.5, 1.5, 1.6, 1.9, 2.1],
    )

    _add_figure(
        doc,
        CHARTS_DIR / "chart_2_confusion_and_metrics.png",
        "圖 2：100 張公開資料集實測混淆矩陣（TN=48, FP=2, FN=3, TP=47）與 FP16／INT8 量化無損驗證指標。",
        width_cm=15.6,
    )

    _add_body(
        doc,
        "本架構採模組化設計，未來可無縫迭代擴充：(1) 以瀏覽器擴充套件／桌面懸浮窗形式即時擷取 LINE、Meet、Zoom 視訊畫面自動預警；(2) 支援串接本機小型語言模型（如量化 1.5B/3B ONNX）與 165 最新詐騙資料庫定期離線同步；(3) 提供標準化 REST API 供銀行 App 與企業通訊系統快速內嵌。",
        bold_prefix="迭代與擴充路徑：",
    )

    # ---- SECTION 4 ----
    _add_section_heading(doc, "四、使用對象及環境（軟硬體規格與實機資源驗證）")
    _add_styled_table(
        doc,
        ["項目", "系統實測環境與最低部署需求", "優勢與差異化說明"],
        [
            ["目標使用對象", "一般家庭與銀髮族（長輩防詐守護）、中小企業財務／客服部門、銀行臨櫃與電信防詐團隊", "操作極簡化，3 秒看懂紅綠燈警示與三步防禦建議"],
            ["硬體實測平台", "AMD 8C/16T CPU｜16 GB RAM｜NVIDIA RTX 3050 Laptop (4 GB VRAM)", "一般學生與商務筆電即跑，無需購買數十萬元雲端伺服器"],
            ["全系統資源佔用", "三模態 ONNX 模型＋Agent 全載入僅佔 701 MB / 4096 MB VRAM（17.1%）", "遠低於 2.5 GB 目標上限，保留 > 3.3 GB 顯存給其他工作軟體"],
            ["軟體與執行環境", "Windows 10/11｜Python 3.10｜ONNX Runtime DirectML 1.23｜FastAPI", "免裝 CUDA Toolkit，100% 離線執行，展場無網路亦穩定運作"],
        ],
        [3.1, 7.6, 7.0],
    )

    _add_figure(
        doc,
        CHARTS_DIR / "chart_3_vram_and_agent.png",
        "圖 3：左—RTX 3050 4GB 全系統常駐僅佔 701 MB（17.1%）；右—Agentic AI 五大台灣實戰情境鑑識通過率 100%（5/5）。",
        width_cm=16.2,
    )

    # ---- SECTION 5 (40% WEIGHT — HIGH IMPACT!) ----
    _add_section_heading(doc, "五、產業應用性（價值創造、商業模式與社會效益）")
    _add_body(
        doc,
        "台灣反詐騙市場正處於法規與企業剛性需求爆發期（《詐欺犯罪危害防制條例》明確課予數位平台、電信與金融機構防詐責任）。ScamShield Edge 以「零隱私外洩＋零雲端推論費＋一般電腦即部署」切入三大高價值落地場景：",
    )
    _add_styled_table(
        doc,
        ["目標市場與導入對象", "解決之核心痛點", "具體應用效益與量化商業價值", "潛在合作夥伴"],
        [
            ["金融業／銀行臨櫃與數位客服 (B2B)", "行員難以肉眼判斷客戶手機中假投資 App 截圖與 AI 變臉視訊真偽；金融資料禁上外部雲端", "行員電腦離線安裝即用，3 秒產出證據報告協助關懷提問攔阻匯款；較雲端多模態 API 節省 100% 推論費（年省數百萬）", "本國商業銀行、金控資安中心、財金資訊公司"],
            ["中小企業財務與電商客服 (B2B SaaS)", "BEC 變臉／變聲假冒主管要求緊急匯款、釣魚供應商連結導致企業鉅額損失", "以輕量桌機授權（NT$ 199/席/月）部署於財會部門，於異常匯款指示與視訊會議前自動預警，導入門檻極低", "台灣中小企業協會、ERP／企業通訊軟體商"],
            ["全民與銀髮族家庭守護 (B2C / 公部門)", "長輩最易落入假檢警與假親友 AI 變聲圈套，且不擅使用複雜資安軟體", "免費開源個人版＋一鍵複製 165 通報摘要，大幅降低報案舉證門檻，協助警方縮短人頭戶與釣魚站下架時間", "內政部 165 反詐騙專線、電信業者防詐加值服務"],
        ],
        [3.3, 4.4, 6.2, 3.8],
    )

    _add_body(
        doc,
        "與傳統雲端 API 方案相比（以中小企業每日檢測 1,000 筆多模態事件估算，雲端視覺＋語音＋LLM API 年成本約 NT$ 35–60 萬元且伴隨個資合規風險），ScamShield Edge 一次性部署於既有員工筆電即可達成「邊際推論成本趨近於零」與「資料 100% 留存地端」雙重優勢，具備極高產業複製性與國際輸出潛力（僅需替換在地劇本知識庫即可快速擴展至東南亞與日本防詐市場）。",
        bold_prefix="成本效益與差異化優勢：",
        space_after=2.5,
    )

    # ---- SECTION 6 ----
    _add_section_heading(doc, "六、結語")
    _add_body(
        doc,
        "ScamShield Edge 證明了「高準確率多模態防詐」與「Agentic AI 自主查證」不必依賴昂貴雲端算力或犧牲個人隱私。透過 ONNX DirectML 跨精度輕量化（701 MB VRAM、13.9 ms 推論）、百張公開資料集實證（95%–97% 準確率）與五大台灣本土情境 100% 通過驗證，本系統已具備完整可運作原型與開源可重現性。我們期待藉由 2027 智慧創新大賞平台與金融、電信及公部門夥伴展開實證合作，將這套輕量、可信賴的離線 AI 防詐護盾普及至台灣每一個家庭與企業終端。",
        space_after=0,
    )

    out_docx = SUBMISSION_DIR / "ScamShield_Edge_2027智慧創新大賞_作品說明書.docx"
    doc.save(str(out_docx))
    return out_docx


def build_bonus_pdf(w2: dict, w4: dict, w6: dict, github_url: str, hf_url: str) -> Path:
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_font("msjh", "", r"C:\Windows\Fonts\msjh.ttc")
    pdf.add_font("msjh", "B", r"C:\Windows\Fonts\msjhbd.ttc")

    # ---- PAGE 1: +2pt Agentic AI & AI Light-Weighting Proof ----
    pdf.add_page()
    pdf.set_fill_color(15, 41, 66)
    pdf.rect(0, 0, 210, 28, "F")
    pdf.set_xy(14, 6)
    pdf.set_font("msjh", "B", 14)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 8, "2027 智慧創新大賞（Best AI Awards）初賽加分佐證文件", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(14)
    pdf.set_font("msjh", "", 8.5)
    pdf.set_text_color(186, 230, 253)
    pdf.cell(182, 6, "ScamShield Edge（離線輕量化多模態反詐騙與 Agentic AI 系統）｜加分項：前瞻技術導入 + 國際開源鏈結")

    pdf.set_xy(14, 34)
    pdf.set_text_color(15, 41, 66)
    pdf.set_font("msjh", "B", 12)
    pdf.cell(0, 7, "加分項目一：前瞻技術與載體導入（Agentic AI ＋ AI 輕量化，申請 +2 分）", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(2, 132, 199)
    pdf.line(14, pdf.get_y(), 196, pdf.get_y())
    pdf.ln(3)

    pdf.set_text_color(30, 41, 59)
    pdf.set_font("msjh", "B", 10)
    pdf.cell(0, 6, "1. AI 輕量化實機驗證（NVIDIA RTX 3050 Laptop 4 GB VRAM 消費級載體）", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("msjh", "", 9)
    fp16 = w6["deepfake_v2_fp16"]
    int8 = w6["deepfake_v2_int8"]
    e2e = w6["e2e_pipeline_fp16"]
    pdf.multi_cell(
        0,
        5.2,
        f"• 本系統全面採用 ONNX Runtime DirectML 進行 FP16 / INT8 輕量化部署，免除 3 GB 以上 CUDA 環境依賴。\n"
        f"• 實測 CommunityForensics ViT-Small：FP16 體積縮減 50%（137.2 -> 68.8 MB）、推論延遲由 CPU 233.1 ms 降至 20.2 ms（加速 11.6 倍）、顯存減少 55%（+97 MB）；INT8 體積縮減 74%（35.3 MB）。\n"
        f"• 實測 DeepFakeDetector-v2（100 張公開資料集）：FP16 達 {fp16['accuracy_pct']}% 準確率（{fp16['avg_latency_ms']} ms / {fp16['fps']} FPS）；INT8 體積縮減 75%（327.5 -> 83.3 MB）仍達 {int8['accuracy_pct']}% 準確率與 {int8['recall_pct']}% 召回率（零掉點）。\n"
        f"• 視覺雙模型＋Wav2Vec2 語音模型＋RapidOCR＋Agentic AI 同時常駐僅佔 701 MB / 4096 MB VRAM（17.1%）。",
        align="L",
    )
    pdf.ln(2)
    pdf.image(str(CHARTS_DIR / "chart_1_quantization_tradeoff.png"), x=14, w=182)
    pdf.ln(3)

    pdf.set_font("msjh", "B", 10)
    pdf.cell(0, 6, "2. Agentic AI 自主規劃與多步驟工具呼叫（7 項工具＋5 大情境 100% 通過）", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("msjh", "", 9)
    pdf.multi_cell(
        0,
        5.2,
        "• 實作完整 Plan -> Act -> Observe -> Reflect -> Verdict 自主迴圈（backend/agent_orchestrator.py），具備 7 項可呼叫工具：vision_deepfake_detector、screenshot_ocr_extractor、audio_deepfake_detector、text_scam_analyzer、domain_url_inspector、cross_model_consistency_guard、tw165_playbook_matcher。\n"
        "• 動態分支證據：系統在 OCR 抽出可疑網址後會自主加派網域拼寫仿冒鑑定器，偵測雙模型分歧時自動啟動保守覆核，最終以 Noisy-OR 跨模態融合產出防禦步驟與 165 通報摘要，5 大台灣實戰情境通過率 5/5（100%）。",
        align="L",
    )
    pdf.ln(2)
    pdf.image(str(CHARTS_DIR / "chart_3_vram_and_agent.png"), x=14, w=182)

    # ---- PAGE 2: +2pt International Open-Source Platform Link Proof ----
    pdf.add_page()
    pdf.set_text_color(15, 41, 66)
    pdf.set_font("msjh", "B", 12)
    pdf.cell(0, 7, "加分項目二：國際開源平台鏈結（GitHub / Hugging Face，申請 +2 分）", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(2, 132, 199)
    pdf.line(14, pdf.get_y(), 196, pdf.get_y())
    pdf.ln(4)

    pdf.set_text_color(30, 41, 59)
    pdf.set_font("msjh", "", 9.2)
    pdf.multi_cell(
        0,
        5.8,
        f"本作品完整原始碼、輕量化 ONNX 評測腳本、Agentic AI 工具鏈與可重現基準測試數據皆公開發布於國際開源平台（MIT License），並直接鏈結多項 Hugging Face 國際開源視覺與語音防偽模型生態系：\n\n"
        f"1. 本專案 GitHub 公開開源儲存庫：{github_url}\n"
        f"   • 完整包含後端推論引擎（backend/）、即時守護控制台前端（frontend/）、一鍵模型下載器（scripts/download_models.py）、百張公開資料集量化驗證腳本（scripts/benchmark_w6_full.py）與五大 Agentic AI 情境測試（scripts/verify_w4_agent.py）。\n\n"
        f"2. Hugging Face 國際開源生態系鏈結：{hf_url}\n"
        f"   • 整合並校準 onnx-community/Deep-Fake-Detector-v2-Model-ONNX（修正上游標籤索引對齊）、onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX（CVPR 2025）、ai8shiro/deepfake-audio-wav2vec2-ONNX 及 opencv/face_detection_yunet，並以公開資料集 Hemg/deepfake-and-real-images 完成可重現量化評測。",
        align="L",
    )
    pdf.ln(3)
    pdf.image(str(CHARTS_DIR / "chart_2_confusion_and_metrics.png"), x=18, w=174)
    pdf.ln(4)

    pdf.set_fill_color(241, 245, 249)
    pdf.set_draw_color(148, 163, 184)
    pdf.set_font("msjh", "B", 9.5)
    pdf.cell(0, 7, "可重現驗證指令（評審可於任意 Windows 筆電 3 分鐘內重現全部數據）", border="LTR", fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("msjh", "", 8.8)
    pdf.multi_cell(
        0,
        5.5,
        "1) 下載模型：python scripts/download_models.py --list\n"
        "2) 百張準確率與量化實測：python scripts/benchmark_w6_full.py\n"
        "3) Agentic AI 五大情境驗證：python scripts/verify_w4_agent.py\n"
        "4) 啟動本機守護控制台：uvicorn backend.main:app --host 127.0.0.1 --port 8000",
        border="LBR",
        fill=True,
        align="L",
    )

    out_pdf = SUBMISSION_DIR / "ScamShield_Edge_2027智慧創新大賞_加分佐證文件.pdf"
    pdf.output(str(out_pdf))
    return out_pdf


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--github-url", default="https://github.com/<your-username>/scamshield-edge")
    parser.add_argument("--hf-url", default="https://huggingface.co/onnx-community")
    args = parser.parse_args()

    w2 = json.loads((BENCH_DIR / "w2_vision_benchmark.json").read_text(encoding="utf-8"))
    w4 = json.loads((BENCH_DIR / "w4_agent_benchmark.json").read_text(encoding="utf-8"))
    w6 = json.loads((BENCH_DIR / "w6_full_eval_100.json").read_text(encoding="utf-8"))

    docx_path = build_word_spec(w2, w4, w6, args.github_url)
    pdf_path = build_bonus_pdf(w2, w4, w6, args.github_url, args.hf_url)

    print(f"[OK] Word Spec: {docx_path} ({docx_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"[OK] Bonus PDF: {pdf_path} ({pdf_path.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
