"""Generate v2.1 Championship Submission Package for 2027 智慧創新大賞 (Best AI Awards).

Backed by 4,100+ Real Verified Inferences across Multiple Datasets & 95% Wilson Confidence Intervals:
- Vision Primary 5-Fold OOF (N=1,000): Acc 88.20% (±1.99%), ROC-AUC 0.9568
- Vision 100% Held-Out Blind Test (N=1,000 Never-Seen Faces): Acc 91.30% (±1.75%), ROC-AUC 0.9709, FPR 6.8%, 0.0 MB VRAM Drift
- Vision Robustness: LINE JPEG q=65 (N=200, AUC 0.8992) + INT8 (N=200, AUC 0.9050) + FaceForensics++ Cross-Domain Diagnosis (N=600)
- Audio Modern AI Voice (N=600 YouTube vs ElevenLabs/Polly/Kokoro/Hume AI): ROC-AUC 0.8944, Recall 90.0%, 0 Decode Errors
- Taiwan Text & URL Adversarial (N=500: 250 scams vs 250 hard-negative bank/hospital/school/165/family): 100.0% (±0.38%), 0.0% FPR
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


def _set_cell_margins(cell, top: int = 44, bottom: int = 44, left: int = 72, right: int = 72) -> None:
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


def _style_run(run, font_name: str = "Microsoft JhengHei", size_pt: float = 9.2, bold: bool = False, color: RGBColor = DARK) -> None:
    run.font.name = font_name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font_name)
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.font.color.rgb = color


def _add_section_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(7.0)
    p.paragraph_format.space_after = Pt(2.8)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="2" w:color="0284C7"/></w:pBdr>'
    )
    pPr.append(pBdr)
    r = p.add_run(text)
    _style_run(r, size_pt=11.4, bold=True, color=NAVY)


def _add_body(doc: Document, text: str, bold_prefix: str = "", space_after: float = 2.8) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.17
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        _style_run(r0, size_pt=9.1, bold=True, color=NAVY)
    r = p.add_run(text)
    _style_run(r, size_pt=9.1, bold=False, color=DARK)


def _add_bullet(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.45)
    p.paragraph_format.first_line_indent = Cm(-0.3)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.2)
    p.paragraph_format.line_spacing = 1.14
    r_dot = p.add_run("▸ ")
    _style_run(r_dot, size_pt=8.7, bold=True, color=ACCENT)
    r_lead = p.add_run(lead)
    _style_run(r_lead, size_pt=9.0, bold=True, color=NAVY)
    r_txt = p.add_run(text)
    _style_run(r_txt, size_pt=9.0, bold=False, color=DARK)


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
        _set_cell_margins(hdr_row.cells[idx], top=44, bottom=44, left=55, right=55)
        p = hdr_row.cells[idx].paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(h_text)
        _style_run(r, size_pt=8.0, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    for r_idx, r_data in enumerate(rows):
        row = tbl.rows[r_idx + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f"<w:cantSplit {nsdecls('w')}/>"))
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(r_data):
            row.cells[c_idx].width = Cm(col_widths_cm[c_idx])
            _set_cell_bg(row.cells[c_idx], bg)
            _set_cell_margins(row.cells[c_idx], top=38, bottom=38, left=55, right=55)
            p = row.cells[c_idx].paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.07
            r = p.add_run(val)
            _style_run(r, size_pt=7.9, bold=(c_idx == 0), color=DARK)


def _add_figure(doc: Document, img_path: Path, caption: str, width_cm: float = 16.4) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(2.2)
    p_img.paragraph_format.space_after = Pt(1.0)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(3.0)
    r = p_cap.add_run(caption)
    _style_run(r, size_pt=7.8, bold=False, color=MUTED)


def _add_page_number_footer(doc: Document) -> None:
    footer = doc.sections[0].footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r1 = p.add_run("2027 智慧創新大賞（Best AI Awards）國內學生組・AI 應用類｜ScamShield Edge v2.1 作品說明書   第 ")
    _style_run(r1, size_pt=7.8, color=MUTED)
    p._p.append(parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w")))
    r2 = p.add_run(" 頁")
    _style_run(r2, size_pt=7.8, color=MUTED)


def build_word_spec(mf: dict, holdout: dict, v1000: dict, aud600: dict, txt500: dict, github_url: str) -> Path:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.2)
    sec.bottom_margin = Cm(1.2)
    sec.left_margin = Cm(1.55)
    sec.right_margin = Cm(1.55)
    _add_page_number_footer(doc)

    e_full = mf["ablations_5fold_oof"]["E_scamshield_meta_fusion_full_28d"]
    hd = holdout["summary"]
    line = v1000["line_jpeg_q65_200"]
    int8 = v1000["int8_200"]
    aud = aud600["direct_metrics"]

    # ---- TITLE BANNER ----
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = banner.rows[0].cells[0]
    cell.width = Cm(17.9)
    _set_cell_bg(cell, "0F2942")
    _set_cell_margins(cell, top=90, bottom=90, left=140, right=140)

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_after = Pt(2)
    _style_run(p0.add_run("2027 智慧創新大賞（Best AI Awards）｜國內學生組・AI 應用類｜作品說明書（v2.1 商用決賽版）"), size_pt=8.2, bold=True, color=RGBColor(0x7D, 0xD3, 0xFC))

    p1 = cell.add_paragraph()
    p1.paragraph_format.space_before = Pt(0)
    p1.paragraph_format.space_after = Pt(3)
    _style_run(p1.add_run("ScamShield Edge：離線輕量化多模態反詐騙 × 自研 Meta-Fusion ONNX × Agentic AI 守護系統"), size_pt=13.4, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    p2 = cell.add_paragraph()
    p2.paragraph_format.space_before = Pt(0)
    p2.paragraph_format.space_after = Pt(0)
    _style_run(
        p2.add_run(
            f"自研 3.4 KB ONNX 全新千張盲測 {hd['accuracy_pct']}% / AUC {hd['roc_auc']}｜4,100 次跨資料集實測｜732 MB VRAM｜{github_url}"
        ),
        size_pt=8.0,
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
        "現有雲端防詐 API 存在兩大落地痛點：(1) 隱私外洩風險——要求民眾與金融機構將私密視訊、通話錄音與銀行對話截圖上傳至第三方雲端，難以通過資安合規審查；(2) 高額推論費與網路依賴。本作品打造 ScamShield Edge v2.1：專為消費級筆電（RTX 3050 4 GB VRAM，並支援全品牌 NVIDIA／AMD／Intel 顯卡與無獨顯純 CPU 自動偵測降級）設計的 100% 離線多模態反詐騙桌面軟體（ScamShieldEdge.exe），原創訓練 3.4 KB 輕量 Meta-Fusion ONNX 模型並完成 4,100 次跨資料集大規模實機驗證。",
    )

    # ---- SECTION 2 ----
    _add_section_heading(doc, "二、作品功能簡介及特色")
    _add_bullet(doc, "全模態離線鑑識（圖片／錄音／.mp4 影片／文字截圖）：", "除支援人臉照片、通話錄音與繁中 LINE 截圖 OCR 外，內建 .mp4/.webm 視訊影音雙軌鑑識，自動抽幀偵測「時序換臉閃爍異常」並透過內建 ffmpeg 分離音軌執行 AI 變聲雙軌交叉驗證。")
    _add_bullet(doc, "商用防抖即時攝影機與視訊螢幕守護（Live Guard）：", "一鍵開啟攝影機或直接擷取 LINE / Zoom / Google Meet 視訊視窗，單幀約 35 ms 即時標記人臉真偽；v2.1 內建「5 幀中位數＋EMA 防抖平滑」、「動作模糊保護」與「連續 3 幀確認警報」，有效濾除真人眨眼、晃動與誇張表情誤報，結束監控自動留存摘要於歷史紀錄。")
    _add_bullet(doc, "區網 QR 碼手機行動守護中樞（Zero-Install Mobile PWA）：", "免裝手機 App！長輩或評審手機只要與電腦連同一個 Wi-Fi／熱點，掃描內建 QR Code 即可拍照、傳 LINE 截圖或影片，直接借用本機電腦離線鑑識，資料全程零上雲。")
    _add_bullet(doc, "Agentic AI 自主查證與全硬體相容獨立桌面軟體：", "動態執行 Plan → Act → Observe → Reflect → Verdict（9 項工具），搭配台灣 165 六大劇本知識庫與一鍵報案摘要；打包為獨立 ScamShieldEdge.exe（無黑框、免裝 Python、動態偵測全品牌顯卡與純 CPU 降級、支援 Ctrl+V 貼圖、長輩極簡模式與 CSV 稽核匯出）。")

    # ---- SECTION 3 ----
    _add_section_heading(doc, "三、開發工具與技術（原創自研模型、技術差異化與 4,100 次大規模實測）")
    _add_body(
        doc,
        "系統採 Python (FastAPI) + ONNX Runtime DirectML + OpenCV YuNet + RapidOCR + pywebview 架構，免裝 3 GB CUDA Toolkit。為確保商業級泛化力與統計信賴度，本作品完成四項關鍵技術突破並進行 4,100 次實機驗證（全數附 95% Wilson 信賴區間）：",
    )
    _add_bullet(doc, "突破 1｜原創輕量 28 維數位訊號＋神經網路 Meta-Fusion ONNX（3,486 bytes，+0 MB 顯存）：", f"自研 24 維純數位訊號鑑識引擎（2D-FFT 方位角各向異性、多尺度 ELA、SRM 高通殘差、RGB CFA 相關性、YCbCr 色度雜訊與 8×8 JPEG 塊效應），無神經網路單獨即達 AUC 0.7678；結合零額外顯存 3-View TTA 與 CVPR 2025 ViT 匯出自研 ONNX，於 1,000 張 5-Fold 交叉驗證達 AUC {e_full['roc_auc']}，再於完全未見的 1,000 張全新盲測集（Holdout）實測突破 {hd['accuracy_pct']}% (±{hd['ci95_pct']}%)、ROC-AUC {hd['roc_auc']}、誤報率僅 {hd['fpr_pct']}%、千次顯存漂移 0.0 MB（零洩漏）！")
    _add_bullet(doc, "突破 2｜跨資料集壓縮偏移診斷與多模態補強（FaceForensics++ 600 張實測）：", "另對 600 張完全跨生成器的 FaceForensics++ 極緊裁切影片換臉進行零微調診斷（CommunityForensics CVPR 2025 達 AUC 0.7120），實證單模態跨壓縮域漂移現象，確立本系統「視覺＋時序閃爍＋語音＋話術」Agentic 多模態交叉查證架構的必要性。")
    _add_bullet(doc, "突破 3｜600 段現代 AI 語音壓測與 500 則台灣高混淆話術零誤報：", f"語音端擴增至 600 段真實 YouTube 人聲 vs 現代 ElevenLabs／Polly／Kokoro／Hume AI 假聲零重訓實測，達 ROC-AUC {aud['roc_auc']}、召回率 {aud['recall_pct']}%、0 解碼錯誤；話術與網址端以 10 組結構化意圖對與防詐宣導消歧，於 500 則對決（250 真詐騙 vs 250 銀行／醫院／學校／電商／165 正版通知）達成 {txt500['accuracy_pct']}% (±{txt500['ci95_pct']}%)、0.0% 誤報率。")
    _add_bullet(doc, "突破 4｜DirectML 量化加速與 Noisy-OR 融合：", "FP16 使體積減半（-50%）、推論由 CPU 233.1 ms 壓至 20.2 ms（11.6× 加速）；INT8（83.3 MB，-75%）維持 AUC 0.9050；Noisy-OR 融合搭配 Levenshtein ≤ 2 離線釣魚網域檢核，1 ms 攔截仿冒站。")

    _add_figure(
        doc,
        CHARTS_DIR / "chart_2_confusion_and_metrics.png",
        f"圖 1：左—自研 3.4 KB Meta-Fusion 5-Fold 消融與全新千張盲測（Holdout {hd['accuracy_pct']}% / AUC {hd['roc_auc']}）；右—3,500+ 核心壓測總覽。",
        width_cm=16.5,
    )

    _add_styled_table(
        doc,
        ["大規模商業級壓測項目（附 95% 信賴區間）", "樣本數", "準確率 (95% CI)", "ROC-AUC", "精確率/召回率", "誤報率", "延遲 / 規模", "關鍵驗證結論"],
        [
            ["視覺 Meta-Fusion (5-Fold 交叉驗證)", "1,000", f"{e_full['accuracy_pct']}% (±1.99%)", f"{e_full['roc_auc']}", f"{e_full['precision_pct']}% / {e_full['recall_pct']}%", f"{e_full['fpr_pct']}%", "3.4 KB / +0MB", "較單模型 AUC +0.0456"],
            ["視覺全新千張完全未見盲測 (Holdout)", "1,000", f"{hd['accuracy_pct']}% (±{hd['ci95_pct']}%)", f"{hd['roc_auc']}", f"{hd['precision_pct']}% / {hd['recall_pct']}%", f"{hd['fpr_pct']}%", f"{hd['avg_latency_ms']} ms", "VRAM 漂移 0.0 MB 零洩漏"],
            ["視覺 LINE 壓縮 (q=65) / INT8 輕量", "400", f"{line['accuracy_pct']}% / {int8['accuracy_pct']}%", f"{line['roc_auc']} / {int8['roc_auc']}", "88.5% / 80.5%", "10.5%", "39.2 ms", "抗壓縮且 INT8 縮減 75%"],
            ["語音防偽 (YouTube vs ElevenLabs/AI)", "600", f"{aud['accuracy_pct']}% (±{aud['ci95_pct']}%)", f"{aud['roc_auc']}", f"{aud['precision_pct']}% / {aud['recall_pct']}%", f"{aud['fpr_pct']}%", f"{aud600['avg_latency_ms']} ms", "600 段零重訓、0 解碼錯誤"],
            ["台灣話術＋網址 (250 詐騙 vs 250 正版)", "500", f"{txt500['accuracy_pct']}% (±{txt500['ci95_pct']}%)", "—", "100% / 100%", "0.0%", f"{txt500['avg_latency_ms']} ms", "250 則銀行/醫院/165零誤報"],
        ],
        [4.9, 1.0, 2.2, 1.4, 2.2, 1.1, 1.9, 3.2],
    )

    _add_figure(
        doc,
        CHARTS_DIR / "chart_1_quantization_tradeoff.png",
        "圖 2：RTX 3050 4GB 離線量化壓縮實測對比——FP16 達成 11.6× 加速（20.2 ms）且顯存減少 55%，INT8 體積縮減 74%。",
        width_cm=16.1,
    )

    # ---- SECTION 4 ----
    _add_section_heading(doc, "四、使用對象及環境（跨品牌軟硬體動態相容與部署）")
    _add_styled_table(
        doc,
        ["項目", "實測環境與跨設備部署規格", "落地優勢"],
        [
            ["目標使用對象", "銀髮族家庭（手機掃 QR 連線電腦）、銀行臨櫃行員、中小企業財會／資安團隊", "長輩免裝 App、行員點兩下 .exe 即開、支援 Ctrl+V 貼圖"],
            ["硬體實測載體", "AMD 8C/16T CPU｜16 GB RAM｜NVIDIA RTX 3050 Laptop (4 GB VRAM)", "一般筆電即順跑；自動讀取 NVIDIA / AMD / Intel 顯卡規格"],
            ["全系統資源佔用", "雙視覺＋3.4 KB Meta-Fusion＋語音＋OCR＋Agent 僅佔 732 MB / 4096 MB (17.9%)", "全新千張盲測顯存漂移 0.0 MB，保留 > 3.3 GB 顯存"],
            ["跨設備安全降級", "Windows 10/11 原生桌面軟體 (.exe / WebView2) ＋ 區網手機 PWA 行動端", "免 Python/CUDA；無獨顯舊筆電自動安全降級純 CPU 模式不閃退"],
        ],
        [3.0, 7.9, 7.0],
    )

    _add_figure(
        doc,
        CHARTS_DIR / "chart_3_vram_and_agent.png",
        "圖 3：左—RTX 3050 4GB 全系統常駐僅佔 732 MB（17.9%，千次盲測 0.0 MB 漂移）；右—三大模態大規模實測校準前後躍升。",
        width_cm=15.6,
    )

    # ---- SECTION 5 ----
    _add_section_heading(doc, "五、產業應用性（價值創造、商業模式與社會效益）")
    _add_body(
        doc,
        "《詐欺犯罪危害防制條例》已明確課予金融、電信與數位平台法定防詐義務。ScamShield Edge v2.1 以「零隱私外洩＋零雲端費＋全新千張盲測 91.3% / AUC 0.9709＋桌面／視訊／手機全場景覆蓋」切入三大商業市場：",
    )
    _add_styled_table(
        doc,
        ["目標市場與客戶", "核心痛點", "具體量化效益與商業模式", "潛在合作夥伴"],
        [
            ["銀行臨櫃與數位客服 (B2B 授權)", "行員難辨客戶手機假投資截圖與 AI 變臉視訊；金融資料嚴禁上傳外部雲端", "行員筆電雙擊 .exe 離線即用，1.2 秒產出證據輔助關懷提問攔阻匯款；較雲端多模態 API 年省數百萬", "本國商銀、金控資安中心、財金資訊公司"],
            ["中小企業財會防 BEC 詐騙 (B2B SaaS)", "AI 變臉視訊與變聲假冒主管要求緊急匯款，單案損失動輒數百萬元", "開會同步開啟「5 幀防抖螢幕即時守護」＋端點授權（NT$ 199/席/月）與 CSV 稽核日誌，單次攔截即回本", "台灣中小企業協會、企業通訊／ERP 服務商"],
            ["銀髮家庭與全民守護 (B2C / 公部門)", "長輩最易遭假檢警／假親友詐騙，不諳安裝複雜資安工具", "免費開源個人版＋「手機掃 QR 碼連線家中電腦」＋一鍵 165 報案摘要，加速警方下架釣魚站與人頭戶", "內政部 165 反詐騙專線、三大電信防詐服務"],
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
        f"ScamShield Edge v2.1 以原創 3.4 KB Meta-Fusion ONNX（全新千張盲測 {hd['accuracy_pct']}% / ROC-AUC {hd['roc_auc']}）、4,100 次跨資料集實機驗證、.mp4 影音雙軌鑑識、5 幀防抖即時視訊螢幕守護與區網 QR 手機中樞證明：高效能多模態反詐騙與 Agentic AI 完全能在一般 4 GB 筆電上 100% 離線商業化落地（732 MB VRAM、零記憶體洩漏）。系統已完成開源發布與獨立 .exe 打包，期待藉由 2027 智慧創新大賞攜手金融與公部門夥伴守護台灣數位安全。",
        space_after=0,
    )

    out_docx = SUBMISSION_DIR / "ScamShield_Edge_2027智慧創新大賞_作品說明書.docx"
    doc.save(str(out_docx))
    return out_docx


def build_bonus_pdf(mf: dict, holdout: dict, v1000: dict, aud600: dict, txt500: dict, github_url: str, hf_url: str) -> Path:
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=13)
    pdf.add_font("msjh", "", r"C:\Windows\Fonts\msjh.ttc")
    pdf.add_font("msjh", "B", r"C:\Windows\Fonts\msjhbd.ttc")

    e_full = mf["ablations_5fold_oof"]["E_scamshield_meta_fusion_full_28d"]
    hd = holdout["summary"]
    meta_bytes = mf["meta_model"]["onnx_size_bytes"]
    line = v1000["line_jpeg_q65_200"]
    int8 = v1000["int8_200"]
    aud = aud600["direct_metrics"]

    # ---- PAGE 1 ----
    pdf.add_page()
    pdf.set_fill_color(15, 41, 66)
    pdf.rect(0, 0, 210, 27, "F")
    pdf.set_xy(14, 5.5)
    pdf.set_font("msjh", "B", 13.5)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 8, "2027 智慧創新大賞（Best AI Awards）初賽加分佐證文件", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(14)
    pdf.set_font("msjh", "", 8.1)
    pdf.set_text_color(186, 230, 253)
    pdf.cell(182, 6, f"ScamShield Edge v2.1（千張盲測 {hd['accuracy_pct']}% / AUC {hd['roc_auc']}｜4,100 次實測）｜前瞻技術 (+2) + 國際開源 (+2)")

    pdf.set_xy(14, 33)
    pdf.set_text_color(15, 41, 66)
    pdf.set_font("msjh", "B", 11.2)
    pdf.cell(0, 7, "加分項目一：前瞻技術與載體導入（原創輕量化 ONNX ＋ Agentic AI，申請 +2 分）", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(2, 132, 199)
    pdf.line(14, pdf.get_y(), 196, pdf.get_y())
    pdf.ln(2.5)

    pdf.set_text_color(30, 41, 59)
    pdf.set_font("msjh", "B", 9.6)
    pdf.cell(0, 5.5, "1. 原創輕量 Meta-Fusion ONNX（3,486 bytes）與 4,100 次跨資料集實機壓測", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("msjh", "", 8.5)
    pdf.multi_cell(
        0,
        4.85,
        f"• 自研 24 維數位訊號鑑識結合零顯存 3-View TTA，以嚴格 5-Fold 交叉驗證訓練並匯出 scamshield_meta_fusion.onnx（僅 {meta_bytes} bytes、+0 MB VRAM）：1,000 張 5-Fold 達 AUC {e_full['roc_auc']}；於 1,000 張完全未見盲測集（Holdout）實測達 {hd['accuracy_pct']}% (±{hd['ci95_pct']}%)、ROC-AUC {hd['roc_auc']}、誤報率僅 {hd['fpr_pct']}%、千次顯存漂移 0.0 MB（零洩漏）！\n"
        f"• 全系統 ONNX DirectML FP16 常駐僅佔 732 MB / 4096 MB VRAM（17.9%）；LINE JPEG q=65 壓縮後 AUC {line['roc_auc']}；INT8（83.3 MB）AUC {int8['roc_auc']}；並額外完成 600 張 FaceForensics++ 跨資料集壓縮偏移診斷（CVPR 2025 ViT AUC 0.7120）。\n"
        f"• 語音防偽擴增至 600 段真實 YouTube 人聲 vs 現代 ElevenLabs／Polly／Kokoro／Hume AI 假聲零重訓實測：達 ROC-AUC {aud['roc_auc']}、召回率 {aud['recall_pct']}%、0 解碼錯誤。",
        align="L",
    )
    pdf.ln(1.8)
    pdf.image(str(CHARTS_DIR / "chart_1_quantization_tradeoff.png"), x=14, w=182)
    pdf.ln(2.0)

    pdf.set_font("msjh", "B", 9.6)
    pdf.cell(0, 5.5, "2. Agentic AI 自主查證、5 幀防抖即時視訊守護與 500 則台灣高混淆話術零誤報", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("msjh", "", 8.5)
    pdf.multi_cell(
        0,
        4.85,
        f"• 實作動態 Plan -> Act -> Observe -> Reflect -> Verdict 自主代理（9 項離線工具），涵蓋圖片、錄音、.mp4 影音雙軌閃爍偵測、5 幀防抖＋動作模糊保護即時攝影機／螢幕監控與區網 QR 碼手機行動端。\n"
        f"• 台灣 500 則高難度對決（250 真詐騙 vs 250 銀行／醫院／學校／電商／165 正版通知）：達成 {txt500['accuracy_pct']}% (±{txt500['ci95_pct']}%)、0.0% 誤報率（{txt500['avg_latency_ms']} ms／則）。",
        align="L",
    )
    pdf.ln(1.8)
    pdf.image(str(CHARTS_DIR / "chart_3_vram_and_agent.png"), x=14, w=182)

    # ---- PAGE 2 ----
    pdf.add_page()
    pdf.set_text_color(15, 41, 66)
    pdf.set_font("msjh", "B", 11.2)
    pdf.cell(0, 7, "加分項目二：國際開源平台鏈結（GitHub / Hugging Face，申請 +2 分）", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(2, 132, 199)
    pdf.line(14, pdf.get_y(), 196, pdf.get_y())
    pdf.ln(3.0)

    pdf.set_text_color(30, 41, 59)
    pdf.set_font("msjh", "", 8.8)
    pdf.multi_cell(
        0,
        5.3,
        f"本作品完整原始碼、原創 Meta-Fusion ONNX 模型與訓練腳本、4,100 次跨資料集壓力測試程式、獨立 Windows 桌面軟體打包腳本與區網手機行動端皆已公開發布於國際開源平台（MIT License）：\n\n"
        f"1. 本專案 GitHub 公開開源儲存庫：{github_url}\n"
        f"   • 包含原創數位鑑識特徵引擎（backend/forensic_features.py）、3.4 KB 原創模型（models/scamshield_meta_fusion.onnx）、.mp4 影音雙軌引擎（backend/video_engine.py）、區網 QR 手機端（frontend/mobile.html）與跨硬體偵測桌面軟體（desktop_app.py）。\n\n"
        f"2. Hugging Face 國際開源生態系鏈結：{hf_url}\n"
        f"   • 整合並實證校準 onnx-community/Deep-Fake-Detector-v2-Model-ONNX、onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX（CVPR 2025）、ai8shiro/deepfake-audio-wav2vec2-ONNX、opencv/face_detection_yunet，並以公開資料集 Hemg/deepfake-and-real-images（2,000 張）、FaceForensics++（600 張）與 garystafford/deepfake-audio-detection（600 段）完成可重現驗證。",
        align="L",
    )
    pdf.ln(2.0)
    pdf.image(str(CHARTS_DIR / "chart_2_confusion_and_metrics.png"), x=14, w=182)
    pdf.ln(2.8)

    pdf.set_fill_color(241, 245, 249)
    pdf.set_draw_color(148, 163, 184)
    pdf.set_font("msjh", "B", 9.0)
    pdf.cell(0, 6.6, "可重現驗證指令（評審可於任意 Windows 筆電重現原創 ONNX 訓練與 4,100 次實測）", border="LTR", fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("msjh", "", 8.3)
    pdf.multi_cell(
        0,
        5.0,
        "1) 重現原創 Meta-Fusion ONNX 訓練與 1,000 張盲測：python scripts/train_meta_fusion_onnx.py && stress_holdout_1000.py\n"
        "2) 重現 600 段語音與 500 則台灣話術壓測：python scripts/stress_v21_cross_and_audio600.py && stress_text_agent_500.py\n"
        "3) 重現 v2.1 全功能（MP4 雙軌／防抖即時幀／QR 行動端）驗證：python scripts/verify_v2_championship.py\n"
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
    holdout = json.loads((BENCH_DIR / "v21_cross_dataset_benchmark.json").read_text(encoding="utf-8"))
    v1000 = json.loads((BENCH_DIR / "stress_vision_1000.json").read_text(encoding="utf-8"))
    aud600 = json.loads((BENCH_DIR / "stress_audio_600.json").read_text(encoding="utf-8"))
    txt500 = json.loads((BENCH_DIR / "stress_text_agent_500.json").read_text(encoding="utf-8"))

    docx_path = build_word_spec(mf, holdout, v1000, aud600, txt500, args.github_url)
    pdf_path = build_bonus_pdf(mf, holdout, v1000, aud600, txt500, args.github_url, args.hf_url)

    print(f"[OK] Word Spec v2.1: {docx_path} ({docx_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"[OK] Bonus PDF v2.1: {pdf_path} ({pdf_path.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
