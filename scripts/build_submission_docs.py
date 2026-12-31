"""Generate v2.4 Submission Package for 2027 智慧創新大賞 (Best AI Awards).

Backed by 10,400 Multi-Domain Verified Inferences & Honest In-Dist / Cross-Dataset Reporting:
- Vision In-Distribution Unseen Holdout (N=3,000): Acc 91.33% (±1.01%), ROC-AUC 0.9685, FPR 8.40%
- Real Expressive Human Faces Negative Blind Test (RAF-DB N=1,500 across 6 emotions + 500 train):
  Expressive Real Face FPR cut from 73.07% -> 0.00% (100.0% specificity, 95% lower bound 99.74%)
- Cross-Dataset Video Face-Swap Diagnostic (FaceForensics++ N=600): Acc 55.50%, ROC-AUC 0.7120
- Modern AI Voice Anti-Spoofing 5-Fold OOF Low-FPR (N=1,200): Acc 84.42% (±2.05%), ROC-AUC 0.9000, FPR 9.17%
- Independent Non-Template TW165 Adversarial & Paraphrase Suite (N=100): Acc 97.00% (±3.71%), FPR 0.00%
- Locked realistic exam (N=302): catches 70.8% of scams vs 14.6% with rules only, FPR 1.2%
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


def _set_cell_margins(cell, top: int = 42, bottom: int = 42, left: int = 70, right: int = 70) -> None:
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
    p.paragraph_format.space_before = Pt(6.8)
    p.paragraph_format.space_after = Pt(2.6)
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="10" w:space="2" w:color="0284C7"/></w:pBdr>'
    )
    pPr.append(pBdr)
    r = p.add_run(text)
    _style_run(r, size_pt=11.3, bold=True, color=NAVY)


def _add_body(doc: Document, text: str, bold_prefix: str = "", space_after: float = 2.6) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.16
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        _style_run(r0, size_pt=9.0, bold=True, color=NAVY)
    r = p.add_run(text)
    _style_run(r, size_pt=9.0, bold=False, color=DARK)


def _add_bullet(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.45)
    p.paragraph_format.first_line_indent = Cm(-0.3)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.0)
    p.paragraph_format.line_spacing = 1.13
    r_dot = p.add_run("▸ ")
    _style_run(r_dot, size_pt=8.6, bold=True, color=ACCENT)
    r_lead = p.add_run(lead)
    _style_run(r_lead, size_pt=8.9, bold=True, color=NAVY)
    r_txt = p.add_run(text)
    _style_run(r_txt, size_pt=8.9, bold=False, color=DARK)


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
        _set_cell_margins(hdr_row.cells[idx], top=42, bottom=42, left=52, right=52)
        p = hdr_row.cells[idx].paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.keep_with_next = True  # never leave a header row alone at a page end
        r = p.add_run(h_text)
        _style_run(r, size_pt=7.9, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    for r_idx, r_data in enumerate(rows):
        row = tbl.rows[r_idx + 1]
        row._tr.get_or_add_trPr().append(parse_xml(f"<w:cantSplit {nsdecls('w')}/>"))
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(r_data):
            row.cells[c_idx].width = Cm(col_widths_cm[c_idx])
            _set_cell_bg(row.cells[c_idx], bg)
            _set_cell_margins(row.cells[c_idx], top=36, bottom=36, left=52, right=52)
            p = row.cells[c_idx].paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.06
            r = p.add_run(val)
            _style_run(r, size_pt=7.8, bold=(c_idx == 0), color=DARK)


def _add_figure(doc: Document, img_path: Path, caption: str, width_cm: float = 16.4) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(2.0)
    p_img.paragraph_format.space_after = Pt(1.0)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(2.8)
    r = p_cap.add_run(caption)
    _style_run(r, size_pt=7.8, bold=False, color=MUTED)


def _add_page_number_footer(doc: Document) -> None:
    footer = doc.sections[0].footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r1 = p.add_run("2027 智慧創新大賞（Best AI Awards）國內學生組・AI 應用類｜ScamShield Edge v2.4 作品說明書   第 ")
    _style_run(r1, size_pt=7.8, color=MUTED)
    p._p.append(parse_xml(r'<w:fldSimple %s w:instr="PAGE"/>' % nsdecls("w")))
    r2 = p.add_run(" 頁")
    _style_run(r2, size_pt=7.8, color=MUTED)


def build_word_spec(v22: dict, rob1k: dict, aud1200: dict, txt1500: dict, ind100: dict, github_url: str) -> Path:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.18)
    sec.bottom_margin = Cm(1.18)
    sec.left_margin = Cm(1.55)
    sec.right_margin = Cm(1.55)
    _add_page_number_footer(doc)

    h3 = v22["holdout_3000_blind"]
    ex = v22["expressive_real_blind_1500"]
    l5 = rob1k["line_jpeg_q65_500"]
    i5 = rob1k["int8_500"]
    aud = aud1200["direct_metrics"]

    # ---- TITLE BANNER ----
    banner = doc.add_table(rows=1, cols=1)
    banner.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = banner.rows[0].cells[0]
    cell.width = Cm(17.9)
    _set_cell_bg(cell, "0F2942")
    _set_cell_margins(cell, top=86, bottom=86, left=138, right=138)

    p0 = cell.paragraphs[0]
    p0.paragraph_format.space_after = Pt(2)
    _style_run(p0.add_run("2027 智慧創新大賞（Best AI Awards）｜國內學生組・AI 應用類｜作品說明書（v2.4 實機驗證版）"), size_pt=8.2, bold=True, color=RGBColor(0x7D, 0xD3, 0xFC))

    p1 = cell.add_paragraph()
    p1.paragraph_format.space_before = Pt(0)
    p1.paragraph_format.space_after = Pt(3)
    _style_run(p1.add_run("ScamShield Edge：離線輕量化多模態反詐騙 × 自研 Meta-Fusion ONNX × 策略式查證系統"), size_pt=13.3, bold=True, color=RGBColor(0xFF, 0xFF, 0xFF))

    p2 = cell.add_paragraph()
    p2.paragraph_format.space_before = Pt(0)
    p2.paragraph_format.space_after = Pt(0)
    _style_run(
        p2.add_run(
            f"10,400 筆多領域實測｜3,000 張同分布盲測 {h3['accuracy_pct']}% / AUC {h3['roc_auc']}｜真人六類表情 0% 誤報｜{github_url}"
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
        "現有方案存在三大痛點：(1) 隱私外洩風險——要求將私密視訊、通話錄音與銀行截圖上傳第三方雲端；(2) 高額推論費與網路依賴；(3) 現成 Deepfake 模型遇到真人嘟嘴、大笑、驚訝等誇張表情誤報率高達 73%。本作品打造 ScamShield Edge v2.4：專為一般消費級筆電（動態相容 NVIDIA／AMD／Intel 與無獨顯純 CPU）設計的 100% 離線多模態反詐騙桌面軟體（ScamShieldEdge.exe），原創訓練 3.4 KB 表情強化 Meta-Fusion ONNX 模型並完成 10,400 筆多領域實機驗證。",
    )

    # ---- SECTION 2 ----
    _add_section_heading(doc, "二、作品功能簡介及特色")
    _add_bullet(doc, "全模態離線鑑識（圖片／LINE .m4a 錄音／.mp4 影片／文字截圖）：", "支援人臉照片（含手機 EXIF 自動轉正）、LINE .m4a/.mp3/.wav 語音全時段抽樣與繁中截圖 OCR；內建 .mp4/.webm 視訊雙軌鑑識，針對臉部區域計算連續相鄰影格之銳利度與偽造分數波動，並分離音軌做雙軌交叉驗證。")
    _add_bullet(doc, "表情強化＋5 幀防抖即時鏡頭與視訊螢幕守護（Live Guard）：", "一鍵開啟攝影機或直接擷取 LINE / Zoom / Google Meet 視訊視窗即時標記人臉真偽；導入「RAF-DB 表情強化 Meta-Fusion ONNX」、「5 幀中位數防抖平滑」、「動作模糊保護」與「連續 4 幀確認警報」，解決真人誇張表情誤判。")
    _add_bullet(doc, "本機資安隔離＋雙入口手機行動守護（隨身離線 PWA × 區網 Token 配對）：", "桌面端預設僅綁定 127.0.0.1；出門可開啟 HTTPS 隨身離線版 PWA（飛航模式本機跑 165 話術與釣魚網址初篩），回家於電腦點擊配對即動態啟用單次隨機 Token 驗證區網通道（隔離歷史紀錄），呼叫家中電腦 GPU 分析影片、語音與截圖 OCR。")
    _add_bullet(doc, "零幻覺策略式多工具查證編排器與獨立桌面軟體：", "以確定性狀態機動態執行 Plan → Act → Observe → Reflect → Verdict（9 項離線工具，0 MB 額外顯存、零幻覺），含 8×8 區塊平坦度檢驗（防止 AI 假證件繞過視覺偵測）與單獨語音輔助保護；打包為獨立 ScamShieldEdge.exe（含 .part 防壞檔下載、Ctrl+V 貼圖與 CSV 匯出）。")

    # ---- SECTION 3 ----
    _add_section_heading(doc, "三、開發工具與技術（原創表情強化 ONNX 與 10,400 筆多領域實測）")
    _add_body(
        doc,
        "系統採 Python (FastAPI) + ONNX Runtime DirectML + OpenCV YuNet + RapidOCR + pywebview 架構，免裝 3 GB CUDA Toolkit。為確保評估嚴謹度，本作品明確區分「同分布盲測」與「跨資料集／非範本對抗測試」，並公開完整誤報率與 95% Wilson 信賴區間：",
    )
    _add_bullet(doc, "突破 1｜原創表情強化 28 維 Meta-Fusion ONNX（3,491 bytes，+0 MB 顯存）：", f"自研 24 維數位訊號鑑識（2D-FFT 方位角各向異性、多尺度 ELA、SRM 高通殘差、RGB CFA 相關性、JPEG 塊效應）結合零額外顯存 3-View TTA，導入 500 張 RAF-DB 真人表情負樣本重訓匯出 ONNX：於 1,500 張未見真人六類表情盲測中，將誤報率由原始模型 {ex['raw_v2_fpr_pct']}% 壓低至 {ex['after_v22_fpr_pct']}%（特異度 100%，95% 下界 99.74%）；於 3,000 張同分布未見人臉盲測集達成 {h3['accuracy_pct']}% (±{h3['ci95_pct']}%)、ROC-AUC {h3['roc_auc']}。")
    _add_bullet(doc, "突破 2｜抗社群壓縮（LINE q=65）、INT8 輕量化與跨資料集誠實診斷：", f"於 500 張模擬 LINE 傳圖壓縮（JPEG q=65）維持 ROC-AUC {l5['roc_auc']}；於 500 張 INT8（83.3 MB 體積縮減 75%）達 {i5['accuracy_pct']}% / ROC-AUC {i5['roc_auc']}；並誠實揭露 600 張跨資料集 FaceForensics++ 視訊壓縮診斷（55.50% / AUC 0.7120），實證單一視覺模型跨壓縮域限制與多模態融合必要性。")
    _add_bullet(doc, "突破 3｜1,200 段語音低誤報 5-Fold 校準與非範本 165 變形話術對抗：", f"語音端於 1,200 段真實 YouTube 人聲 vs ElevenLabs／Polly／Kokoro／Hume AI 假聲採嚴格 5-Fold 低誤報校準，達準確率 {aud['accuracy_pct']}% (±{aud['ci95_pct']}%)、ROC-AUC {aud['roc_auc']}，並將真人誤報率壓低至 {aud['fpr_pct']}%；話術與網域端具備全半形／零寬字元／簡轉繁／空格拆字正規化與 `@` 偽裝網址攔截，於 100 則非範本獨立對抗集達 {ind100['accuracy_pct']}%（0.0% 誤報）；另以 CPU 語意模型辨識換句話說的詐騙，在 302 則訓練前鎖定的考題中，抓到率由 14.6% 提升至 70.8%（誤報 1.2%）。")
    _add_bullet(doc, "突破 4｜DirectML 量化加速與全系統省顯存：", "FP16 體積減半、延遲由 CPU 233.1 ms 壓至 20.2 ms（11.6× 加速）；全三模態＋Meta-Fusion＋查證編排常駐 RTX 3050 僅佔 584 MB / 4096 MB（14.3%，單模型推論約 212 MB），連續壓測顯存零洩漏。")

    _add_figure(
        doc,
        CHARTS_DIR / "chart_2_confusion_and_metrics.png",
        f"圖 1：左—1,500 張真人表情照的誤報率（{ex['raw_v2_fpr_pct']}%→{ex['after_v22_fpr_pct']}%）；右—各項偵測的抓到率與誤報率。",
        width_cm=16.5,
    )

    _add_styled_table(
        doc,
        ["多領域實測項目（區分同分布與跨分布／非範本）", "樣本", "準確率/特異度", "ROC-AUC", "精確率/召回率", "誤報率", "延遲/規模", "驗證結論"],
        [
            ["視覺同分布未見盲測 (Hemg Holdout)", "3,000", f"{h3['accuracy_pct']}% (±{h3['ci95_pct']}%)", f"{h3['roc_auc']}", f"{h3['precision_pct']}% / {h3['recall_pct']}%", f"{h3['fpr_pct']}%", "3.4 KB/+0MB", "同分布未見切分 ±1.01%"],
            ["真人六類表情抗誤報盲測 (RAF-DB)", "1,500", "100.0% (下界99.74%)", "—", "100% 真人通過", f"{ex['after_v22_fpr_pct']}%", "3.4 KB/+0MB", f"誤報由 {ex['raw_v2_fpr_pct']}% 降至 0%"],
            ["跨資料集換臉診斷 (FaceForensics++)", "600", "55.50% (跨分布)", "0.7120", "—", "—", "21.8 ms", "揭露跨壓縮域偏移限制"],
            ["視覺 LINE 壓縮 (q=65) / INT8 輕量", "1,000", f"{l5['accuracy_pct']}% / {i5['accuracy_pct']}%", f"{l5['roc_auc']} / {i5['roc_auc']}", "88.1% / 88.8%", "10.6–11%", "35–149 ms", "壓縮與 75% 量化高穩健"],
            ["語音防偽 5-Fold 低誤報校準 (.m4a/AI)", "1,200", f"{aud['accuracy_pct']}% (±{aud['ci95_pct']}%)", f"{aud['roc_auc']}", f"{aud['precision_pct']}% / {aud['recall_pct']}%", f"{aud['fpr_pct']}%", f"{aud1200['avg_latency_ms']} ms", f"真人誤報壓至 {aud['fpr_pct']}%"],
            ["獨立非範本 165 變形話術＋@釣魚對抗", "100", f"{ind100['accuracy_pct']}% (±{ind100['ci95_pct']}%)", "—", f"{ind100['precision_pct']}% / {ind100['recall_pct']}%", f"{ind100['fpr_pct']}%", f"{ind100['avg_latency_ms']} ms", "簡體/空格/換句話說/0%誤報"],
            ["真實手法考題 (訓練前鎖定，自行改寫)", "302", "86.1%", "—", "98.0% / 70.8%", "1.2%", "約 10 ms", "只靠規則僅抓到 14.6%"],
        ],
        [4.9, 1.0, 2.3, 1.4, 2.1, 1.1, 1.9, 3.2],
    )

    _add_figure(
        doc,
        CHARTS_DIR / "chart_1_quantization_tradeoff.png",
        "圖 2：RTX 3050 4GB 離線量化壓縮實測對比——FP16 達成 11.6× 加速（20.2 ms）且顯存減少 55%，INT8 體積縮減 74%。",
        width_cm=16.0,
    )

    # ---- SECTION 4 ----
    _add_section_heading(doc, "四、使用對象及環境（跨品牌軟硬體動態相容與部署）")
    _add_styled_table(
        doc,
        ["項目", "實測環境與跨設備部署規格", "落地優勢"],
        [
            ["目標使用對象", "銀髮族家庭（手機掃 QR 連線電腦）、銀行臨櫃行員、中小企業財會／資安團隊", "長輩免裝 App、行員點兩下 .exe 即開、支援 Ctrl+V 貼圖"],
            ["硬體實測載體", "AMD 8C/16T CPU｜16 GB RAM｜NVIDIA RTX 3050 Laptop (4 GB VRAM)", "透過 Windows 登錄檔動態偵測全品牌 NVIDIA／AMD／Intel 顯卡"],
            ["全系統資源佔用", "雙視覺＋3.4 KB Meta-Fusion＋語音＋OCR＋Agent 僅佔 584 MB / 4096 MB (14.3%)", "萬筆壓測顯存零洩漏，保留 > 3.3 GB 顯存不卡其他軟體"],
            ["跨設備安全降級", "Windows 10/11 原生桌面軟體 (.exe / WebView2) ＋ 區網手機 PWA 行動端", "免 Python/CUDA、背景零閃窗；無獨顯筆電自動降級純 CPU 模式"],
        ],
        [3.0, 7.9, 7.0],
    )

    _add_figure(
        doc,
        CHARTS_DIR / "chart_3_vram_and_agent.png",
        "圖 3：左—RTX 3050 4GB 全系統常駐僅佔 584 MB（14.3%）；右—各類詐騙訊息抓到率（求職與假親友仍待加強）。",
        width_cm=15.6,
    )

    # ---- SECTION 5 ----
    _add_section_heading(doc, "五、產業應用性（價值創造、商業模式與社會效益）")
    _add_body(
        doc,
        "《詐欺犯罪危害防制條例》已明確課予金融、電信與數位平台法定防詐義務。ScamShield Edge v2.4 以「零隱私外洩＋零雲端費＋10,400 筆實測驗證＋低誤報保護＋桌面／視訊／手機全場景覆蓋」切入三大落地情境：",
    )
    _add_styled_table(
        doc,
        ["目標市場與客戶", "核心痛點", "具體量化效益與商業模式", "潛在合作夥伴"],
        [
            ["銀行臨櫃與數位客服 (B2B 授權)", "行員難辨客戶手機假投資截圖與 AI 變臉視訊；金融資料嚴禁上傳外部雲端", "行員筆電雙擊 .exe 離線即用，1.1 秒產出證據輔助關懷提問攔阻匯款；較雲端多模態 API 年省數百萬", "本國商銀、金控資安中心、財金資訊公司"],
            ["中小企業財會防 BEC 詐騙 (B2B SaaS)", "AI 變臉視訊與變聲假冒主管要求緊急匯款，單案損失動輒數百萬元", "開會同步開啟「表情強化＋5 幀防抖螢幕守護」＋端點授權（NT$ 199/席/月）與 CSV 稽核日誌，單次攔截即回本", "台灣中小企業協會、企業通訊／ERP 服務商"],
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
        f"ScamShield Edge v2.4 以原創 3.4 KB 表情強化 Meta-Fusion ONNX（3,000 張同分布盲測 {h3['accuracy_pct']}% / ROC-AUC {h3['roc_auc']}、1,500 張真人六類表情 0% 誤報）、1,200 段低誤報校準語音（FPR {aud['fpr_pct']}%、支援 LINE .m4a）、100 則非範本變形話術對抗集（{ind100['accuracy_pct']}%）與單次 Token 驗證區網手機協同證明：高效能多模態反詐騙查證系統完全能在一般 4 GB 筆電上 100% 離線安全落地。系統已完成開源發布與獨立 .exe 打包，期待藉由 2027 智慧創新大賞攜手產業夥伴守護台灣數位安全。",
        space_after=0,
    )

    out_docx = SUBMISSION_DIR / "ScamShield_Edge_2027智慧創新大賞_作品說明書.docx"
    doc.save(str(out_docx))
    return out_docx


def build_bonus_pdf(v22: dict, rob1k: dict, aud1200: dict, txt1500: dict, ind100: dict, github_url: str, hf_url: str) -> Path:
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=13)
    pdf.add_font("msjh", "", r"C:\Windows\Fonts\msjh.ttc")
    pdf.add_font("msjh", "B", r"C:\Windows\Fonts\msjhbd.ttc")

    h3 = v22["holdout_3000_blind"]
    ex = v22["expressive_real_blind_1500"]
    l5 = rob1k["line_jpeg_q65_500"]
    i5 = rob1k["int8_500"]
    aud = aud1200["direct_metrics"]

    # ---- PAGE 1 ----
    pdf.add_page()
    pdf.set_fill_color(15, 41, 66)
    pdf.rect(0, 0, 210, 27, "F")
    pdf.set_xy(14, 5.5)
    pdf.set_font("msjh", "B", 13.5)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 8, "2027 智慧創新大賞（Best AI Awards）初賽加分佐證文件", new_x="LMARGIN", new_y="NEXT")
    pdf.set_x(14)
    pdf.set_font("msjh", "", 8.0)
    pdf.set_text_color(186, 230, 253)
    pdf.cell(182, 6, f"ScamShield Edge v2.4（10,400 筆實測｜3,000 張同分布盲測 {h3['accuracy_pct']}%｜語音誤報壓至 {aud['fpr_pct']}%）｜前瞻技術 (+2) + 國際開源 (+2)")

    pdf.set_xy(14, 33)
    pdf.set_text_color(15, 41, 66)
    pdf.set_font("msjh", "B", 11.2)
    pdf.cell(0, 7, "加分項目一：前瞻技術與載體導入（原創輕量化 ONNX ＋ 策略式多工具查證，申請 +2 分）", new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(2, 132, 199)
    pdf.line(14, pdf.get_y(), 196, pdf.get_y())
    pdf.ln(2.5)

    pdf.set_text_color(30, 41, 59)
    pdf.set_font("msjh", "B", 9.6)
    pdf.cell(0, 5.5, "1. 原創表情強化 Meta-Fusion ONNX（3,491 bytes）與多領域嚴謹壓測", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("msjh", "", 8.45)
    pdf.multi_cell(
        0,
        4.8,
        f"• 自研 24 維數位訊號鑑識結合零顯存 3-View TTA，導入 500 張 RAF-DB 真人表情負樣本訓練匯出 scamshield_meta_fusion.onnx（僅 3,491 bytes、+0 MB VRAM）：於 1,500 張未見真人六類表情盲測中，誤報率由原始模型 {ex['raw_v2_fpr_pct']}% 驟降至 {ex['after_v22_fpr_pct']}%（95% 下界 99.74%）；於 3,000 張同分布未見人臉盲測達 {h3['accuracy_pct']}% (±{h3['ci95_pct']}%)、ROC-AUC {h3['roc_auc']}。\n"
        f"• 全系統 ONNX DirectML FP16 常駐僅佔 584 MB / 4096 MB VRAM（14.3%，單模型約 212 MB）；LINE JPEG q=65（500 張）AUC {l5['roc_auc']}；INT8（500 張，體積縮減 75%）達 {i5['accuracy_pct']}% / AUC {i5['roc_auc']}；並誠實揭露 FaceForensics++ 600 張跨資料集壓縮診斷（55.50% / AUC 0.7120）。\n"
        f"• 語音防偽於 1,200 段真實 YouTube 人聲 vs 現代 AI 假聲完成嚴格 5-Fold 低誤報校準：達準確率 {aud['accuracy_pct']}%、ROC-AUC {aud['roc_auc']}，真人誤報率壓低至 {aud['fpr_pct']}%，並支援 LINE .m4a 音檔。",
        align="L",
    )
    pdf.ln(1.8)
    pdf.image(str(CHARTS_DIR / "chart_1_quantization_tradeoff.png"), x=14, w=182)
    pdf.ln(2.0)

    pdf.set_font("msjh", "B", 9.6)
    pdf.cell(0, 5.5, "2. 零幻覺策略式查證編排、本機資安強化與非範本 165 變形話術對抗", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("msjh", "", 8.45)
    pdf.multi_cell(
        0,
        4.8,
        f"• 實作確定性 Plan -> Act -> Observe -> Reflect -> Verdict 查證編排器（9 項離線工具、零幻覺），含 8×8 區塊平坦度檢驗、.mp4 連續幀臉部穩定度鑑識、5 幀防抖即時螢幕守護與單次 Token 驗證區網手機協同。\n"
        f"• 具備全半形／零寬字元／簡轉繁／拆字正規化與 `@` 偽裝網址攔截：於 100 則非範本獨立變形對抗集達 {ind100['accuracy_pct']}%（0.0% 誤報）；加入 CPU 語意模型後，302 則訓練前鎖定考題的抓到率由 14.6% 提升至 70.8%（誤報 1.2%）。",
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
        f"本作品完整原始碼、原創表情強化 Meta-Fusion ONNX 模型與訓練腳本、10,300 筆跨領域壓力測試程式、獨立 Windows 桌面軟體打包腳本與區網手機行動端皆已公開發布於國際開源平台（MIT License）：\n\n"
        f"1. 本專案 GitHub 公開開源儲存庫：{github_url}\n"
        f"   • 包含原創數位鑑識特徵引擎（backend/forensic_features.py）、3.4 KB 原創表情強化模型（models/scamshield_meta_fusion.onnx）、.mp4 影音雙軌引擎（backend/video_engine.py）、區網 QR 手機端（frontend/mobile.html）與跨硬體偵測桌面軟體（desktop_app.py）。\n\n"
        f"2. 自研 ONNX 模型卡與 Hugging Face 開源鏈結：{hf_url}\n"
        f"   • 發布本專案自研 28 維表情強化融合模型（scamshield_meta_fusion.onnx，3,491 bytes）與完整訓練／限制模型卡（models/HF_MODEL_CARD_README.md）；基底推論則整合並實證校準上游開源模型 onnx-community/Deep-Fake-Detector-v2-Model-ONNX、onnx-community/CommunityForensics-DeepfakeDet-ViT-ONNX（CVPR 2025）、ai8shiro/deepfake-audio-wav2vec2-ONNX 與 opencv/face_detection_yunet。",
        align="L",
    )
    pdf.ln(2.0)
    pdf.image(str(CHARTS_DIR / "chart_2_confusion_and_metrics.png"), x=14, w=182)
    pdf.ln(2.8)

    pdf.set_fill_color(241, 245, 249)
    pdf.set_draw_color(148, 163, 184)
    pdf.set_font("msjh", "B", 9.0)
    pdf.cell(0, 6.6, "可重現驗證指令（評審可於任意 Windows 筆電重現表情強化訓練與 10,300 筆實測）", border="LTR", fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("msjh", "", 8.3)
    pdf.multi_cell(
        0,
        5.0,
        "1) 抓取跨領域資料集：python scripts/fetch_v22_10k_datasets.py\n"
        "2) 重現表情強化 ONNX 訓練＋4,500 張盲測：python scripts/train_meta_fusion_v22_expr.py\n"
        "3) 重現 1,200 段語音＋1,000 次抗壓縮/INT8＋1,500 則話術：python scripts/stress_v22_10k_suite.py && stress_text_agent_1500.py\n"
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
    parser.add_argument("--hf-url", default="https://huggingface.co/Welie905/scamshield-meta-fusion-onnx")
    args = parser.parse_args()

    v22 = json.loads((BENCH_DIR / "v22_expr_and_holdout3000.json").read_text(encoding="utf-8"))
    rob1k = json.loads((BENCH_DIR / "stress_robustness_1000.json").read_text(encoding="utf-8"))
    aud1200 = json.loads((BENCH_DIR / "stress_audio_1200.json").read_text(encoding="utf-8"))
    txt1500 = json.loads((BENCH_DIR / "stress_text_agent_1500.json").read_text(encoding="utf-8"))
    ind100 = json.loads((BENCH_DIR / "independent_tw165_eval.json").read_text(encoding="utf-8"))

    docx_path = build_word_spec(v22, rob1k, aud1200, txt1500, ind100, args.github_url)
    pdf_path = build_bonus_pdf(v22, rob1k, aud1200, txt1500, ind100, args.github_url, args.hf_url)

    print(f"[OK] Word Spec v2.4: {docx_path} ({docx_path.stat().st_size / (1024*1024):.2f} MB)")
    print(f"[OK] Bonus PDF v2.4: {pdf_path} ({pdf_path.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
