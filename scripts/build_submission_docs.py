"""Generate v2.0 Championship Submission Package for 2027 智慧創新大賞 (Best AI Awards).

Backed by:
- Self-Trained Original 28-dim Forensic Meta-Fusion ONNX (3,486 bytes, 0 MB extra VRAM):
  5-Fold OOF on 1,000 disjoint faces -> ROC-AUC 0.9568 (+0.0456), Acc 88.20%, Recall 86.80% (+8.6%)
- 1,800+ Commercial Stress Inferences (Vision 1,400 + Audio 200 89.5% + Taiwan Text/URL 200 100.0%)
- Full-Stack Edge Features: .mp4 Dual-Track AV & Temporal Flicker, Live Webcam/Screen Guard,
  Zero-Install LAN QR Mobile Companion PWA, and Standalone Portable ScamShieldEdge.exe.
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


def _set_cell_margins(cell, top: int = 46, bottom: int = 46, left: int = 75, right: int = 75) -> None:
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


def _style_run(run, font_name: str = "Microsoft JhengHei", size_pt: float = 9.3, bold: bool = False, color: RGBColor = DARK) -> None:
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.font.color.rgb = color


def _add_section_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(7.5)
    p.paragraph_format.space_after = Pt(3.0)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="2" w:color="0284C7"/></w:pBdr>'
    )
    pPr.append(pBdr)
    r = p.add_run(text)
    _style_run(r, size_pt=11.5, bold=True, color=NAVY)


def _add_body(doc: Document, text: str, bold_prefix: str = "", space_after: float = 3.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.18
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        _style_run(r0, size_pt=9.2, bold=True, color=NAVY)
    r = p.add_run(text)
    _style_run(r, size_pt=9.2, bold=False, color=DARK)


def _add_bullet(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.45)
    p.paragraph_format.first_line_indent = Cm(-0.3)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.4)
    p.paragraph_format.line_spacing = 1.15
    r_dot = p.add_run("▸ ")
    _style_run(r_dot, size_pt=8.8, bold=True, color=ACCENT)
    r_lead = p.add_run(lead)
    _style_run(r_lead, size_pt=9.1, bold=True, color=NAVY)
    r_txt = p.add_run(text)
    _style_run(r_txt, size_pt=9.1, bold=False, color=DARK)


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
        _set_cell_margins(hdr_row.cells[idx], top=46, bottom=46, left=60, right=60)
        p = hdr_row.cells[idx].paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h_text)
        _style_run(r, size_pt=8.2, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    for r_idx, r_data in enumerate(rows):
        row = tbl.rows[r_idx + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f"<w:cantSplit {nsdecls('w')}/>"))
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(r_data):
            row.cells[c_idx].width = Cm(col_widths_cm[c_idx])
            _set_cell_bg(row.cells[c_idx], bg)
            _set_cell_margins(row.cells[c_idx], top=40, bottom=40, left=60, right=60)
            p = row.cells[c_idx].paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.08
            r = p.add_run(val)
            _style_run(r, size_pt=8.1, bold=(c_idx == 0), color=DARK)


def _add_figure(doc: Document, img_path: Path, caption: str, width_cm: float = 16.4) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(2.5)
    p_img.paragraph_format.space_after = Pt(1.2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(3.5)
    r = p_cap.add_run(caption)
    _style_run(r, size_pt=7.9, bold=False, color=MUTED)


def _add_page_number_footer(doc: Document) -> None:
    footer = doc.sections[0].footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r1 = p.add_run("2027 智慧創新大賞（Best AI Awards）國內學生組・AI 應用類｜ScamShield Edge v2.0 作品說明書   第 ")
    _style_run(r1, size_pt=7.8, color=MUTED)
    p._p.append(parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w")))
    r2 = p.add_run(" 頁")
    _style_run(r2, size_pt=7.8, color=MUTED)


def build_word_spec(mf: dict, v1000: dict, aud200: dict, txt200: dict, github_url: str) -> Path:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.25)
    sec.bottom_margin = Cm(1.25)
    sec.left_margin = Cm(1.55)
    sec.right_margin = Cm(1.55)
    _add_page_number_footer(doc)

    e_full = mf["ablations_5fold_oof"]["E_scamshield_meta_fusion_full_28d"]
    meta_bytes = mf["meta_model"]["onnx_size_bytes"]
    e2e = v1000["e2e_1000_fp16"]
    line = v1000["line_jpeg_q65_200"]
    int8 = v1000["int8_200"]
    aud = aud200["direct_metrics"]

    # ---- TITLE BANNER ----
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = banner.rows[0].cells[0]
    cell.width = Cm(17.9)
    _set_cell_bg(cell, "0F2942")
    _set_cell_margins(cell, top=95, bottom=95, left=140, right=140)

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_after = Pt(2)
    _style_run(p0.add_run("2027 智慧創新大賞（Best AI Awards）｜國內學生組・AI 應用類｜作品說明書（v2.0 決賽級版本）"), size_pt=8.3, bold=True, color=RGBColor(0x7D, 0xD3, 0xFC))

    p1 = cell.add_paragraph()
    p1.paragraph_format.space_before = Pt(0)
    p1.paragraph_format.space_after = Pt(3)
    _style_run(p1.add_run("ScamShield Edge：離線輕量化多模態反詐騙 × 自研 Meta-Fusion ONNX × Agentic AI 守護系統"), size_pt=13.5, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    p2 = cell.add_paragraph()
    p2.paragraph_format.space_before = Pt(0)
    p2.paragraph_format.space_after = Pt(0)
    _style_run(
        p2.add_run(
            f"自研 3.4 KB Meta-Fusion 達 ROC-AUC {e_full['roc_auc']}｜1,800+ 次實機壓測｜RTX 3050 僅佔 732 MB VRAM｜開源：{github_url}"
        ),
        size_pt=8.1,
        color=RGBColor(0xE2, 0xE8, 0xF0),
    )

    # ---- SECTION 1 ----
    _add_section_heading(doc, "一、創意發想背景及概述")
    _add_body(
        doc,
        "台灣面臨高度 AI 化的複合式詐騙威脅：內政部 165 統計顯示，假投資飆股、假檢警監管帳戶與 AI 換臉／變聲假親友案件持續攀升。傳統防詐軟體僅能比對靜態黑名單，無法攔截詐騙集團同時結合 Deepfake 視訊換臉、ElevenLabs AI 語音克隆與免洗釣魚網域發動的跨模態攻擊。",
    )
    _add_body(
        doc,
        "現有雲端防詐 API 存在兩大落地痛點：(1) 隱私外洩風險——要求民眾與金融機構將私密視訊、通話錄音與銀行對話截圖上傳至第三方雲端，難以通過資安合規審查；(2) 高額推論費與網路依賴。本作品打造 ScamShield Edge v2.0：專為消費級筆電（RTX 3050 4 GB VRAM）設計的 100% 離線多模態反詐騙桌面軟體（ScamShieldEdge.exe），原創訓練 3.4 KB 輕量 Meta-Fusion ONNX 模型並結合 Agentic AI 自主查證、.mp4 影音雙軌鑑識、即時鏡頭／視訊螢幕守護與區網 QR 碼手機免安裝連線。",
    )

    # ---- SECTION 2 ----
    _add_section_heading(doc, "二、作品功能簡介及特色")
    _add_bullet(doc, "全模態離線鑑識（圖片／錄音／.mp4 影片／文字截圖）：", "除支援人臉照片、通話錄音與繁中 LINE 截圖 OCR 外，v2.0 新增 .mp4/.webm 視訊影音雙軌鑑識，自動抽幀偵測「時序換臉閃爍異常」並透過內建 ffmpeg 分離音軌執行 AI 變聲雙軌交叉驗證。")
    _add_bullet(doc, "即時攝影機與視訊會議螢幕監控（Live Guard）：", "一鍵開啟攝影機或直接擷取 LINE / Zoom / Google Meet 視訊視窗，單幀僅 ~35 ms 即時於畫面繪製人臉防偽框與高風險警示，真正守護進行中的視訊通話。")
    _add_bullet(doc, "區網 QR 碼手機行動守護中樞（Zero-Install Mobile PWA）：", "免裝手機 App！長輩或評審手機只要與電腦連同一個 Wi-Fi／熱點，掃描軟體內建 QR Code 即可拍照、傳 LINE 截圖或影片，直接借用家中電腦 RTX 3050 完成離線鑑識，資料全程零上雲。")
    _add_bullet(doc, "Agentic AI 自主查證與商業級獨立桌面軟體：", "動態執行 Plan → Act → Observe → Reflect → Verdict（9 項工具），搭配台灣 165 六大劇本知識庫與一鍵報案摘要；打包為獨立 ScamShieldEdge.exe（無黑框、免裝 Python、純 CPU 舊筆電自動降級相容、支援 Ctrl+V 直接貼圖、長輩極簡模式與 CSV 稽核匯出）。")

    # ---- SECTION 3 ----
    _add_section_heading(doc, "三、開發工具與技術（原創自研模型、技術差異化與 1,800+ 次實測驗證）")
    _add_body(
        doc,
        "系統採 Python (FastAPI) + ONNX Runtime DirectML + OpenCV YuNet + RapidOCR + pywebview 架構，免裝 3 GB CUDA Toolkit。為克服開源單一模型泛化瓶頸，本作品完成四項可量化驗證的核心技術創新：",
    )
    _add_bullet(doc, "創新 1｜原創輕量 28 維數位訊號＋神經網路 Meta-Fusion ONNX（僅 3,486 bytes，+0 MB 顯存）：", "自研 24 維純數位訊號鑑識引擎（2D-FFT 多頻段與方位角各向異性、多尺度 ELA q=90/75、SRM 高通雜訊殘差、RGB CFA 感測器去馬賽克相關性、YCbCr 色度雜訊比與 8×8 JPEG 塊效應），單靠訊號特徵無神經網路即達 AUC 0.7678；再與零額外顯存 3-View TTA（原圖／鏡像／中心裁切）及 CVPR 2025 ViT 融合，以嚴格 5-Fold 無洩漏交叉驗證訓練 2 層 MLP 並匯出標準 ONNX，在 1,000 張不重複人臉上將 ROC-AUC 由 0.9112 躍升至 0.9568（+0.0456）、召回率由 78.2% 提升至 86.8%（+8.6%）。")
    _add_bullet(doc, "創新 2｜DirectML 跨精度量化與雙模態實證校準：", "FP16 使體積減半（-50%）、延遲由 CPU 233.1 ms 降至 20.2 ms（11.6× 加速）；INT8 壓縮 75%（83.3 MB）維持 AUC 0.9050。語音端以 5-Fold Platt 校準 Wav2Vec2，在 200 段真實 YouTube 人聲 vs 現代 ElevenLabs／Polly／Kokoro／Hume AI 假聲測試中，準確率由 49.0% 躍升至 89.5%（AUC 0.8873、誤報率僅 9.0%）。")
    _add_bullet(doc, "創新 3｜結構化意圖對與「官方防詐宣導／App 介面」雙重抗誤報防護：", "設計 10 組台灣詐騙意圖對與官方宣導語境消歧，於 200 筆高混淆測試（100 真詐騙 vs 100 真實銀行刷卡通知、.gov.tw 公文與 165 宣導）達成 100.0% 準確率與 0.0% 誤報率（0.25 ms／則）；另設 UI 截圖護欄防止純文字 App 截圖誤觸視覺誤報。")
    _add_bullet(doc, "創新 4｜Noisy-OR 跨模態複合融合與離線拼寫仿冒網域鑑定：", "以 Noisy-OR 搭配多模態複合加權與編輯距離（Levenshtein ≤ 2）離線網域檢核，1 ms 精準攔截 cathaybkk-vip.xyz、mvdis-tw.top 等仿冒網址，並保留千次連續推論零顯存洩漏（VRAM 漂移 -10 MB）。")

    _add_figure(
        doc,
        CHARTS_DIR / "chart_2_confusion_and_metrics.png",
        f"圖 1：左—v2.0 自研 28 維 Meta-Fusion ONNX ({meta_bytes} bytes) 嚴格 5-Fold 消融實驗（AUC 0.911→{e_full['roc_auc']}）；右—1,800+ 次三模態商業級實戰壓測總覽。",
        width_cm=16.5,
    )

    _add_styled_table(
        doc,
        ["商業級實戰壓測與消融驗證項目", "樣本數", "準確率", "ROC-AUC", "精確率/召回率", "誤報率", "延遲 / 規模", "關鍵驗證結論"],
        [
            ["v2.0 自研 Meta-Fusion ONNX (5-Fold)", "1,000", f"{e_full['accuracy_pct']}%", f"{e_full['roc_auc']}", f"{e_full['precision_pct']}% / {e_full['recall_pct']}%", f"{e_full['fpr_pct']}%", "3.4 KB / +0MB", "較單模型 AUC +0.0456"],
            ["視覺 LINE 壓縮抗干擾 (JPEG q=65)", "200", f"{line['accuracy_pct']}%", f"{line['roc_auc']}", f"{line['precision_pct']}% / {line['recall_pct']}%", f"{line['fpr_pct']}%", f"{line['avg_latency_ms']} ms", "壓縮後 AUC 僅降 0.0126"],
            ["視覺 INT8 極致量化 (壓縮 75%)", "200", f"{int8['accuracy_pct']}%", f"{int8['roc_auc']}", f"{int8['precision_pct']}% / {int8['recall_pct']}%", f"{int8['fpr_pct']}%", f"{int8['avg_latency_ms']} ms", "83.3 MB 維持高精度"],
            ["語音防偽 (YouTube vs ElevenLabs/AI)", "200", f"{aud['accuracy_pct']}%", f"{aud['roc_auc']}", f"{aud['precision_pct']}% / {aud['recall_pct']}%", f"{aud['fpr_pct']}%", f"{aud200['avg_latency_ms']} ms", "5-Fold Platt (49→89.5%)"],
            ["台灣話術＋網址 (真詐騙 vs 銀行正版)", "200", f"{txt200['accuracy_pct']}%", "—", f"{txt200['precision_pct']}% / {txt200['recall_pct']}%", f"{txt200['fpr_pct']}%", f"{txt200['avg_latency_ms']} ms", "100 則高混淆正版零誤報"],
        ],
        [5.1, 1.1, 1.3, 1.3, 2.5, 1.2, 2.1, 3.3],
    )

    _add_figure(
        doc,
        CHARTS_DIR / "chart_1_quantization_tradeoff.png",
        "圖 2：RTX 3050 4GB 離線量化壓縮實測對比——FP16 達成 11.6× 加速（20.2 ms）且顯存減少 55%，INT8 體積縮減 74%。",
        width_cm=16.2,
    )

    # ---- SECTION 4 ----
    _add_section_heading(doc, "四、使用對象及環境（軟硬體規格與跨裝置落地部署）")
    _add_styled_table(
        doc,
        ["項目", "實測環境與部署方式", "落地優勢"],
        [
            ["目標使用對象", "銀髮族家庭（手機掃 QR 連線電腦）、銀行臨櫃行員、中小企業財會／資安團隊", "長輩免裝 App、行員點兩下 .exe 即開、支援 Ctrl+V 貼圖"],
            ["硬體實測載體", "AMD 8C/16T CPU｜16 GB RAM｜NVIDIA RTX 3050 Laptop (4 GB VRAM)", "一般筆電即可順跑，無需採購高價 AI 伺服器"],
            ["全系統資源佔用", "雙視覺＋3.4 KB Meta-Fusion＋語音＋OCR＋Agent 僅佔 732 MB / 4096 MB (17.9%)", "千次連續壓測顯存漂移 -10 MB，保留 > 3.3 GB 顯存"],
            ["軟體與跨設備相容", "Windows 10/11 原生桌面軟體 (.exe / WebView2) ＋ 區網手機 PWA 行動端", "免 Python/CUDA，無獨顯筆電自動降級純 CPU 模式不閃退"],
        ],
        [3.0, 7.9, 7.0],
    )

    _add_figure(
        doc,
        CHARTS_DIR / "chart_3_vram_and_agent.png",
        "圖 3：左—RTX 3050 4GB 全系統常駐僅佔 732 MB（17.9%，Meta-Fusion 額外顯存 0 MB）；右—三大模態實戰校準與自研融合消融對比。",
        width_cm=15.8,
    )

    # ---- SECTION 5 ----
    _add_section_heading(doc, "五、產業應用性（價值創造、商業模式與社會效益）")
    _add_body(
        doc,
        "《詐欺犯罪危害防制條例》已明確課予金融、電信與數位平台法定防詐義務。ScamShield Edge v2.0 以「零隱私外洩＋零雲端費＋AUC 0.9568 實證＋桌面／視訊／手機全場景覆蓋」切入三大高價值商業市場：",
    )
    _add_styled_table(
        doc,
        ["目標市場與客戶", "核心痛點", "具體量化效益與商業模式", "潛在合作夥伴"],
        [
            ["銀行臨櫃與數位客服 (B2B 授權)", "行員難辨客戶手機假投資截圖與 AI 變臉視訊；金融資料嚴禁上傳外部雲端", "行員筆電雙擊 .exe 離線即用，1.2 秒產出證據輔助關懷提問攔阻匯款；較雲端多模態 API 年省數百萬", "本國商銀、金控資安中心、財金資訊公司"],
            ["中小企業財會防 BEC 詐騙 (B2B SaaS)", "AI 變臉視訊與變聲假冒主管要求緊急匯款，單案損失動輒數百萬元", "開會同步開啟「螢幕即時守護」＋端點授權（NT$ 199/席/月）與 CSV 稽核日誌，單次攔截即回收數十年成本", "台灣中小企業協會、企業通訊／ERP 服務商"],
            ["銀髮家庭與全民守護 (B2C / 公部門)", "長輩最易遭假檢警／假親友詐騙，不諳安裝複雜資安工具", "免費開源個人版＋「手機掃 QR 碼連線家中電腦 GPU」＋一鍵 165 報案摘要，加速警方下架釣魚站與人頭戶", "內政部 165 反詐騙專線、三大電信防詐服務"],
        ],
        [3.3, 4.2, 6.6, 3.8],
    )

    _add_body(
        doc,
        "以中小企業每日檢測 1,000 筆多模態事件估算，雲端視覺＋語音＋LLM API 年費高達 NT$ 35–60 萬元且伴隨個資風險；本系統部署於既有筆電即可達成「邊際推論成本趨近於零」與「資料 100% 留存地端」。模組化劇本設計亦僅需替換在地知識庫，即可快速複製輸出日本與東南亞防詐市場。",
        bold_prefix="成本優勢與國際擴充性：",
        space_after=2.0,
    )

    # ---- SECTION 6 ----
    _add_section_heading(doc, "六、結語")
    _add_body(
        doc,
        f"ScamShield Edge v2.0 以原創 3.4 KB Meta-Fusion ONNX（千張人臉 5-Fold ROC-AUC {e_full['roc_auc']}）、1,800+ 次三模態實戰壓測、.mp4 影音雙軌鑑識、即時視訊螢幕守護與區網 QR 手機中樞證明：高效能多模態反詐騙與 Agentic AI 完全能在一般 4 GB 筆電上 100% 離線商業化落地（732 MB VRAM、零記憶體洩漏）。系統已完成開源發布與獨立 .exe 打包，期待藉由 2027 智慧創新大賞攜手金融與公部門夥伴守護台灣數位安全。",
        space_after=0,
    )

    out_docx = SUBMISSION_DIR / "ScamShield_Edge_2027智慧創新大賞_作品說明書.docx"
    doc.save(str(out_docx))
    return out_docx


def build_bonus_pdf(mf: dict, v1000: dict, aud200: dict, txt200: dict, github_url: str, hf_url: str) -> Path:
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=13)
    pdf.add_font("msjh", "", r"C:\Windows\Fonts\msjh.ttc")
    pdf.add_font("msjh", "B", r"C:\Windows\Fonts\msjhbd.ttc")

    e_full = mf["ablations_5fold_oof"]["E_scamshield_meta_fusion_full_28d"]
    meta_bytes = mf["meta_model"]["onnx_size_bytes"]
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
    pdf.set_font("msjh", "", 8.2)
    pdf.set_text_color(186, 230, 253)
    pdf.cell(182, 6, f"ScamShield Edge v2.0（自研 Meta-Fusion AUC {e_full['roc_auc']}）｜申請加分：前瞻技術導入 (+2) + 國際開源鏈結 (+2)")

    pdf.set_xy(14, 33)
    pdf.set_text_color(15, 41, 66)
    pdf.set_font("msjh", "B", 11.2)
    pdf.cell(0, 7, "加分項目一：前瞻技術與載體導入（原創輕量化 ONNX ＋ Agentic AI，申請 +2 分）", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(2, 132, 199)
    pdf.line(14, pdf.get_y(), 196, pdf.get_y())
    pdf.ln(2.5)

    pdf.set_text_color(30, 41, 59)
    pdf.set_font("msjh", "B", 9.6)
    pdf.cell(0, 5.5, "1. 原創輕量 Meta-Fusion ONNX（3,486 bytes）與 1,800+ 次 RTX 3050 實機壓測", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("msjh", "", 8.6)
    pdf.multi_cell(
        0,
        4.9,
        f"• 自研 24 維數位訊號鑑識（FFT 方位角各向異性、多尺度 ELA、SRM 高通殘差、RGB CFA 相關性）結合零額外顯存 3-View TTA，以嚴格 5-Fold 無洩漏交叉驗證訓練並匯出 scamshield_meta_fusion.onnx（僅 {meta_bytes} bytes、+0 MB VRAM），在 1,000 張不重複人臉上將 ROC-AUC 由 0.9112 躍升至 {e_full['roc_auc']}（準確率 {e_full['accuracy_pct']}%、召回率由 78.2% 升至 {e_full['recall_pct']}%）。\n"
        f"• 全系統 ONNX DirectML FP16 常駐僅佔 732 MB / 4096 MB VRAM（17.9%），千次壓測顯存漂移 {e2e['vram_stability']['drift_mb']} MB（零洩漏）；模擬 LINE JPEG q=65 壓縮後 AUC {line['roc_auc']}；INT8（83.3 MB）AUC {int8['roc_auc']}。\n"
        f"• 語音防偽（200 段 YouTube 真人 vs ElevenLabs／Polly／Kokoro／Hume AI）經 5-Fold Platt 校準達 {aud['accuracy_pct']}% 準確率（AUC {aud['roc_auc']}、誤報率僅 {aud['fpr_pct']}%）。",
        align="L",
    )
    pdf.ln(2)
    pdf.image(str(CHARTS_DIR / "chart_1_quantization_tradeoff.png"), x=14, w=182)
    pdf.ln(2.2)

    pdf.set_font("msjh", "B", 9.6)
    pdf.cell(0, 5.5, "2. Agentic AI 自主查證、.mp4 影音雙軌鑑識與即時視訊守護", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("msjh", "", 8.6)
    pdf.multi_cell(
        0,
        4.9,
        f"• 實作動態 Plan -> Act -> Observe -> Reflect -> Verdict 自主代理（9 項離線工具），支援圖片、語音、.mp4 視訊雙軌閃爍偵測、即時鏡頭／視訊會議螢幕監控與區網 QR 碼手機行動端。\n"
        f"• 台灣 200 筆高難度對決（100 真詐騙 vs 100 正版銀行／.gov.tw 公文／165 宣導）：達 {txt200['accuracy_pct']}% 準確率、{txt200['fpr_pct']}% 誤報率（{txt200['avg_latency_ms']} ms／則）。",
        align="L",
    )
    pdf.ln(2)
    pdf.image(str(CHARTS_DIR / "chart_3_vram_and_agent.png"), x=14, w=182)

    # ---- PAGE 2: +2pt International Open-Source Platform Link Proof ----
    pdf.add_page()
    pdf.set_text_color(15, 41, 66)
    pdf.set_font("msjh", "B", 11.2)
    pdf.cell(0, 7, "加分項目二：國際開源平台鏈結（GitHub / Hugging Face，申請 +2 分）", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(2, 132, 199)
    pdf.line(14, pdf.get_y(), 196, pdf.get_y())
    pdf.ln(3.2)

    pdf.set_text_color(30, 41, 59)
    pdf.set_font("msjh", "", 8.9)
    pdf.multi_cell(
        0,
        5.4,
        f"本作品完整原始碼、原創 Meta-Fusion ONNX 訓練與 5-Fold 消融腳本、1,800+ 次多模態壓力測試程式、獨立 Windows 桌面軟體打包腳本與區網手機行動端皆已公開於國際開源平台（MIT License）：\n\n"
        f"1. 本專案 GitHub 公開開源儲存庫：{github_url}\n"
        f"   • 包含原創數位鑑識特徵引擎（backend/forensic_features.py）、Meta-Fusion ONNX 訓練與匯出器（scripts/train_meta_fusion_onnx.py）、.mp4 影音雙軌引擎（backend/video_engine.py）、區網 QR 手機端（frontend/mobile.html）與原生桌面軟體入口（desktop_app.py）。\n\n"
        f"2. Hugging Face 國際開源生態系鏈結：{hf_url}\n"
        f"   • 整合並實證校準 onnx-community/Deep-Fake-Detector-v2-Model-ONNX、onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX（CVPR 2025）、ai8shiro/deepfake-audio-wav2vec2-ONNX、opencv/face_detection_yunet，並以公開資料集 Hemg/deepfake-and-real-images（1,000 張）與 garystafford/deepfake-audio-detection（200 段）完成可重現驗證。",
        align="L",
    )
    pdf.ln(2.2)
    pdf.image(str(CHARTS_DIR / "chart_2_confusion_and_metrics.png"), x=14, w=182)
    pdf.ln(3.0)

    pdf.set_fill_color(241, 245, 249)
    pdf.set_draw_color(148, 163, 184)
    pdf.set_font("msjh", "B", 9.1)
    pdf.cell(0, 6.8, "可重現驗證指令（評審可於任意 Windows 筆電重現原創 ONNX 訓練與 1,800+ 次實測）", border="LTR", fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("msjh", "", 8.4)
    pdf.multi_cell(
        0,
        5.1,
        "1) 重現原創 Meta-Fusion ONNX 訓練與 5-Fold 消融：python scripts/train_meta_fusion_onnx.py\n"
        "2) 重現視覺 1,400 次＋語音 200 段＋話術 200 筆壓測：python scripts/stress_vision_1000.py && stress_audio_200.py && stress_text_agent_200.py\n"
        "3) 重現 v2.0 影音雙軌／即時幀／手機 QR 端對端驗證：python scripts/verify_v2_championship.py\n"
        "4) 獨立桌面軟體啟動：雙擊 dist/ScamShieldEdge/ScamShieldEdge.exe（或 python desktop_app.py）",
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

    mf = json.loads((BENCH_DIR / "v2_meta_fusion_1000.json").read_text(encoding="utf-8"))
    v1000 = json.loads((BENCH_DIR / "stress_vision_1000.json").read_text(encoding="utf-8"))
    aud200 = json.loads((BENCH_DIR / "stress_audio_200.json").read_text(encoding="utf-8"))
    txt200 = json.loads((BENCH_DIR / "stress_text_agent_200.json").read_text(encoding="utf-8"))

    docx_path = build_word_spec(mf, v1000, aud200, txt200, args.github_url)
    pdf_path = build_bonus_pdf(mf, v1000, aud200, txt200, args.github_url, args.hf_url)

    print(f"[OK] Word Spec v2.0: {docx_path} ({docx_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"[OK] Bonus PDF v2.0: {pdf_path} ({pdf_path.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
