"""ScamShield Edge — Agentic AI Autonomous Verification Orchestrator (W4).

Implements a true Plan -> Act -> Observe -> Reflect -> Verdict multi-step agent loop:
- Dynamically chooses tools based on supplied modalities (image / audio / text).
- Adaptively triggers follow-up forensic tools (URL homograph/typo-squatting inspector,
  cross-modal disagreement reflection, Taiwan 165 playbook matching) based on intermediate observations.
- Uses Noisy-OR probabilistic fusion + multi-modal corroboration amplification so a lethal
  scam in one modality is never diluted by a benign signal in another.
- 100% offline-first (< 1s total) so exhibition/judging demos never fail on unstable Wi-Fi.
"""

from __future__ import annotations

import datetime
import time
from dataclasses import asdict, dataclass
from typing import Any

from PIL import Image

from backend.agent_tools import inspect_urls_tool, match_165_playbook_tool
from backend.audio_engine import AudioDeepfakeEngine
from backend.deepfake_engine import DualDeepfakeEngine
from backend.ocr_engine import OfflineOcrEngine


@dataclass
class AgentTraceStep:
    step_id: int
    phase: str  # PLAN | ACT | OBSERVE | REFLECT | VERDICT
    tool_name: str
    reasoning_zh: str
    output_summary_zh: str
    duration_ms: float


class ScamVerificationAgent:
    """Autonomous multi-modal anti-scam verification agent running 100% locally on Edge hardware."""

    def __init__(
        self,
        vision_engine: DualDeepfakeEngine,
        audio_engine: AudioDeepfakeEngine,
        ocr_engine: OfflineOcrEngine,
    ):
        self.vision_engine = vision_engine
        self.audio_engine = audio_engine
        self.ocr_engine = ocr_engine

    @staticmethod
    def _risk_level(score: float) -> str:
        if score >= 75.0:
            return "CRITICAL"
        if score >= 50.0:
            return "HIGH"
        if score >= 25.0:
            return "MEDIUM"
        return "LOW"

    @staticmethod
    def _fuse_multimodal_risk(
        vision_score: float | None,
        audio_score: float | None,
        text_score: float | None,
        url_score: float | None,
    ) -> tuple[float, str, list[str]]:
        """Noisy-OR probabilistic fusion + Multi-Modal Corroboration Amplification."""
        active: list[tuple[str, float, float]] = []
        if vision_score is not None:
            active.append(("影像偽造偵測", vision_score / 100.0, 0.92))
        if audio_score is not None:
            active.append(("語音偽造偵測", audio_score / 100.0, 0.90))
        if text_score is not None:
            active.append(("詐騙話術解析", text_score / 100.0, 0.95))
        if url_score is not None and url_score > 0:
            active.append(("可疑網域鑑定", url_score / 100.0, 0.92))

        if not active:
            return 0.0, "無可分析證據", []

        # Noisy-OR: P(scam) = 1 - prod(1 - w_i * p_i)
        survival = 1.0
        for _, p, w in active:
            survival *= max(0.0, 1.0 - w * p)
        base_prob = 1.0 - survival

        # Count independent high-risk modalities (>= 0.45)
        flagged = [name for name, p, _ in active if p >= 0.45]
        amplification_notes: list[str] = []
        if len(flagged) >= 2:
            # Independent corroboration bonus (capped at 0.99)
            bonus = 0.08 * (len(flagged) - 1)
            base_prob = min(0.99, base_prob + bonus)
            amplification_notes.append(
                f"跨模態交叉證實：同時命中 {len(flagged)} 項獨立高風險證據（{'＋'.join(flagged)}），啟動複合詐騙加權警示。"
            )

        final_score = round(base_prob * 100.0, 1)

        # Classify attack vector pattern
        has_media = (vision_score or 0) >= 50.0 or (audio_score or 0) >= 50.0
        has_social = (text_score or 0) >= 40.0 or (url_score or 0) >= 35.0
        if has_media and has_social:
            attack_pattern = "多模態深度偽造複合詐騙（AI 假影音＋詐騙話術／釣魚）"
        elif has_media:
            attack_pattern = "單模態 AI 深度偽造影音風險（疑似換臉／變聲）"
        elif has_social:
            attack_pattern = "社交工程話術／釣魚網站詐騙"
        else:
            attack_pattern = "低風險／未見明確詐騙複合特徵"

        return final_score, attack_pattern, amplification_notes

    @staticmethod
    def _build_165_report_text(
        verdict_level: str,
        final_score: float,
        playbook: dict,
        evidence_bullets: list[str],
        urls: list[str],
        phones: list[str],
        accounts: list[str],
    ) -> str:
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        lines = [
            f"【ScamShield Edge 165 反詐騙查證摘要｜{ts}】",
            f"• 綜合風險等級：{verdict_level}（{final_score}/100）",
            f"• 判定劇本類型：{playbook['name_zh']}（{playbook['playbook_id']}）",
        ]
        if urls:
            lines.append(f"• 涉案可疑網址：{', '.join(urls)}")
        if phones:
            lines.append(f"• 涉案聯絡電話：{', '.join(phones)}")
        if accounts:
            lines.append(f"• 涉案匯款帳號：{', '.join(accounts)}")
        if evidence_bullets:
            lines.append("• AI 關鍵鑑定證據：")
            for b in evidence_bullets[:5]:
                lines.append(f"  - {b}")
        lines.append("※ 本報告由離線邊緣 AI 系統自動產出，僅供防詐預警與 165 專線報案參考。")
        return "\n".join(lines)

    def investigate(
        self,
        image: Image.Image | None = None,
        audio_bytes: bytes | None = None,
        raw_text: str | None = None,
        include_overlay: bool = True,
    ) -> dict[str, Any]:
        t_start = time.perf_counter()
        trace: list[AgentTraceStep] = []
        step_no = 0

        def record(phase: str, tool: str, reason: str, summary: str, dt_ms: float) -> None:
            nonlocal step_no
            step_no += 1
            trace.append(
                AgentTraceStep(
                    step_id=step_no,
                    phase=phase,
                    tool_name=tool,
                    reasoning_zh=reason,
                    output_summary_zh=summary,
                    duration_ms=round(dt_ms, 2),
                )
            )

        # ---- PHASE 1: PLAN ----
        t_plan = time.perf_counter()
        planned_tools: list[str] = []
        if image is not None:
            planned_tools.extend(["vision_deepfake_detector", "screenshot_ocr_extractor"])
        if audio_bytes is not None:
            planned_tools.append("audio_deepfake_detector")
        if raw_text and raw_text.strip():
            planned_tools.append("text_scam_analyzer")

        record(
            "PLAN",
            "agent_planner",
            f"收到多模態輸入（影像={'有' if image else '無'}、語音={'有' if audio_bytes else '無'}、文字={'有' if raw_text else '無'}），動態規劃查證工具鏈。",
            f"排程執行 {len(planned_tools)} 項初步鑑定工具：{', '.join(planned_tools) or '無'}",
            (time.perf_counter() - t_plan) * 1000.0,
        )

        vision_res: dict | None = None
        ocr_res: dict | None = None
        audio_res: dict | None = None
        text_res: dict | None = None
        url_res: dict | None = None

        combined_text_parts: list[str] = []
        evidence_bullets: list[str] = []

        # ---- PHASE 2: ACT & OBSERVE (Initial Modality Tools) ----
        if image is not None:
            # Tool A: Vision Deepfake Detection
            t0 = time.perf_counter()
            vision_res = self.vision_engine.analyze_image(image, include_overlay=include_overlay)
            dt = (time.perf_counter() - t0) * 1000.0
            record(
                "ACT",
                "vision_deepfake_detector",
                "對上傳畫面執行 YuNet 人臉偵測與 RTX 3050 FP16 雙模型 Deepfake 偽造鑑定。",
                f"偵測到 {vision_res['faces_detected']} 張人臉，影像偽造風險 {vision_res['risk_score_100']}/100（{vision_res['risk_level']}），模式={vision_res['resolution_mode']}。",
                dt,
            )
            if vision_res["risk_score_100"] >= 50.0:
                evidence_bullets.append(
                    f"影像偽造風險達 {vision_res['risk_score_100']}/100（{vision_res['risk_level']}），偵測到高度疑似 AI 生成／換臉特徵。"
                )

            # Tool B: Offline Traditional Chinese Screenshot OCR
            t0 = time.perf_counter()
            ocr_res = self.ocr_engine.analyze_screenshot(image)
            dt = (time.perf_counter() - t0) * 1000.0
            if ocr_res["extracted_text"]:
                combined_text_parts.append(ocr_res["extracted_text"])
            record(
                "ACT",
                "screenshot_ocr_extractor",
                "對影像同步執行離線繁體中文 OCR，擷取對話文字、匯款帳號與可疑網址。",
                f"擷取 {ocr_res['line_count']} 行文字，截圖文字初判風險 {ocr_res['scam_analysis']['text_risk_score_100']}/100。",
                dt,
            )

        if audio_bytes is not None:
            t0 = time.perf_counter()
            audio_res = self.audio_engine.analyze_audio_bytes(audio_bytes)
            dt = (time.perf_counter() - t0) * 1000.0
            record(
                "ACT",
                "audio_deepfake_detector",
                "對語音執行 Wav2Vec2 FP16 反偽造推論與聲學頻譜特徵分析（偵測 AI 語音克隆）。",
                f"分析 {audio_res['duration_sec']} 秒語音（{audio_res['chunks_analyzed']} 區段），偽造風險 {audio_res['risk_score_100']}/100（{audio_res['risk_level']}）。",
                dt,
            )
            if audio_res["risk_score_100"] >= 50.0:
                evidence_bullets.append(
                    f"語音偽造風險達 {audio_res['risk_score_100']}/100（{audio_res['risk_level']}），聲紋呈現異常 AI 合成特徵。"
                )

        if raw_text and raw_text.strip():
            combined_text_parts.append(raw_text.strip())

        merged_text = "\n".join(combined_text_parts).strip()
        if merged_text:
            t0 = time.perf_counter()
            text_res = self.ocr_engine.analyze_text_indicators(merged_text)
            dt = (time.perf_counter() - t0) * 1000.0
            cats = [c["label_zh"] for c in text_res["matched_categories"]]
            record(
                "OBSERVE",
                "text_scam_analyzer",
                "整合所有文字來源（使用者輸入＋OCR 截圖文字）進行台灣 165 詐騙話術、電話與帳號萃取。",
                f"話術風險 {text_res['text_risk_score_100']}/100，命中類別：{', '.join(cats) if cats else '無'}；抽出網址 {len(text_res['urls'])} 個、電話 {len(text_res['phone_numbers'])} 組、疑似帳號 {len(text_res['possible_bank_accounts'])} 組。",
                dt,
            )
            for c in text_res["matched_categories"]:
                evidence_bullets.append(
                    f"命中【{c['label_zh']}】話術關鍵字：{', '.join(c['matched_keywords'][:4])}"
                )

        # ---- PHASE 3: ADAPTIVE FOLLOW-UP TOOLS & REFLECTION ----
        extracted_urls = text_res["urls"] if text_res else []
        extracted_phones = text_res["phone_numbers"] if text_res else []
        extracted_accounts = text_res["possible_bank_accounts"] if text_res else []

        if extracted_urls:
            t0 = time.perf_counter()
            url_res = inspect_urls_tool(extracted_urls)
            dt = (time.perf_counter() - t0) * 1000.0
            record(
                "REFLECT",
                "domain_url_inspector",
                f"偵測到 {len(extracted_urls)} 個外部網址，自主加派網域鑑識工具（檢查拼寫仿冒、高風險 TLD、短網址與字元亂度）。",
                f"最高網址風險 {url_res['max_url_risk_100']}/100；檢出詳細特徵共 {sum(len(f['flags']) for f in url_res['findings'])} 項。",
                dt,
            )
            for f in url_res["findings"]:
                if f["risk_score"] >= 25.0:
                    evidence_bullets.append(f"可疑網址 {f['url']}：{'；'.join(f['flags'][:2])}")

        # Reflect on vision dual-model disagreement if applicable
        if vision_res and vision_res["faces"]:
            max_disagree = max(f["model_disagreement"] for f in vision_res["faces"])
            if max_disagree >= 0.35:
                record(
                    "REFLECT",
                    "cross_model_consistency_guard",
                    "偵測到臉部專家模型與場景鑑識模型出現顯著分歧，啟動保守覆核策略。",
                    f"最大模型分歧度 {max_disagree:.2f}，已標記需結合話術與網址證據做跨模態判讀。",
                    0.5,
                )

        # Adaptive UI-Screenshot Context Guard:
        # Pure App/Settings/Chat UI screenshots (>= 4 OCR lines & 0 human faces) contain flat digital
        # UI pixels that camera-vs-AI detectors falsely score ~35-45% synthetic. Focus risk on OCR/URL instead!
        v_score = vision_res["risk_score_100"] if vision_res is not None else None
        is_pure_ui_screenshot = (
            vision_res is not None
            and ocr_res is not None
            and vision_res["faces_detected"] == 0
            and ocr_res["line_count"] >= 4
        )
        if is_pure_ui_screenshot:
            raw_v = v_score
            v_score = None
            record(
                "REFLECT",
                "ui_screenshot_context_guard",
                f"偵測到本圖為純介面／文字截圖（擷取 {ocr_res['line_count']} 行文字、無人臉），數位介面像素不適用相機照片偽造判讀。",
                f"已自動排除數位 UI 像素干擾（原始影像分數 {raw_v}），改以 OCR 話術與網域鑑識作為主判依據，防止正常 App 截圖誤報。",
                0.3,
            )

        # Adaptive Playbook Matching
        a_score = audio_res["risk_score_100"] if audio_res is not None else None
        t_score = text_res["text_risk_score_100"] if text_res is not None else None
        u_score = url_res["max_url_risk_100"] if url_res is not None else None

        t0 = time.perf_counter()
        matched_cat_ids = [c["category_id"] for c in text_res["matched_categories"]] if text_res else []
        playbook = match_165_playbook_tool(
            matched_categories=matched_cat_ids,
            vision_risk=v_score or 0.0,
            audio_risk=a_score or 0.0,
            url_risk=u_score or 0.0,
        )
        dt = (time.perf_counter() - t0) * 1000.0
        record(
            "REFLECT",
            "tw165_playbook_matcher",
            "綜合多模態異常證據，比對台灣 165 六大反詐騙劇本知識庫並推演詐騙集團下一步。",
            f"對應劇本：【{playbook['name_zh']}】（{playbook['playbook_id']}）。",
            dt,
        )

        # ---- PHASE 4: CROSS-MODAL VERDICT & ACTIONABLE ADVISORY ----
        t0 = time.perf_counter()
        final_score, attack_pattern, amp_notes = self._fuse_multimodal_risk(v_score, a_score, t_score, u_score)
        verdict_level = self._risk_level(final_score)
        evidence_bullets.extend(amp_notes)

        if verdict_level == "CRITICAL":
            headline_zh = f"⚠️ 極高風險詐騙警報！高度疑似【{playbook['name_zh']}】，請立即停止匯款與互動！"
        elif verdict_level == "HIGH":
            headline_zh = f"🚨 高風險警示！偵測到明顯異常特徵（{playbook['name_zh']}），請先掛斷並向 165 或親友反查。"
        elif verdict_level == "MEDIUM":
            headline_zh = "⚡ 中度風險提醒：發現部分可疑跡象，涉及金錢或個資前務必再次核實對方身分。"
        else:
            headline_zh = "✅ 目前判定為低風險，未發現明顯 AI 偽造或高風險詐騙話術。"

        report_165_text = self._build_165_report_text(
            verdict_level=verdict_level,
            final_score=final_score,
            playbook=playbook,
            evidence_bullets=evidence_bullets,
            urls=extracted_urls,
            phones=extracted_phones,
            accounts=extracted_accounts,
        )
        dt = (time.perf_counter() - t0) * 1000.0
        record(
            "VERDICT",
            "multimodal_verdict_synthesizer",
            "以 Noisy-OR 跨模態融合與複合加權產出最終風險裁決、白話防禦建議與 165 通報摘要。",
            f"最終風險 {final_score}/100（{verdict_level}）｜攻擊型態：{attack_pattern}",
            dt,
        )

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        return {
            "verdict": {
                "final_risk_score_100": final_score,
                "risk_level": verdict_level,
                "attack_pattern_zh": attack_pattern,
                "headline_zh": headline_zh,
                "playbook": playbook,
                "evidence_bullets_zh": evidence_bullets,
                "report_165_copy_text": report_165_text,
            },
            "modality_scores": {
                "vision_risk_100": v_score,
                "audio_risk_100": a_score,
                "text_risk_100": t_score,
                "url_risk_100": u_score,
            },
            "agent_trace": [asdict(s) for s in trace],
            "details": {
                "vision": vision_res,
                "ocr": ocr_res,
                "audio": audio_res,
                "text": text_res,
                "url_forensics": url_res,
            },
            "total_agent_latency_ms": total_ms,
        }
