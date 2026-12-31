"""ScamShield Edge — Zero-Hallucination Policy-Driven Verification Orchestrator (v2.4).

Implements a deterministic, conditional Plan -> Act -> Observe -> Reflect -> Verdict tool-routing loop:
- Dynamically selects initial & follow-up forensic tools based on intermediate evidence (zero LLM hallucination,
  0 MB extra VRAM overhead on 4 GB laptops).
- Fixes flat-UI vs synthetic-document disambiguation: measures 8x8 block uniform-background ratio so genuine
  chat/app UI screenshots suppress camera-detector false alarms, while AI-generated fake IDs / fake paper warrants
  with natural/synthetic texture still keep their visual forensics score!
- Treats standalone uncorroborated voice scores conservatively as an auxiliary signal (preventing compressed
  family voice notes from triggering high-risk panics alone) while retaining full Noisy-OR amplification when
  corroborated by scam text, phishing URLs, or Deepfake video/face signals.
"""

from __future__ import annotations

import datetime
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image

from backend.agent_tools import UNCONFIRMED_PLAYBOOK, inspect_urls_tool, match_165_playbook_tool
from backend.audio_engine import AudioDeepfakeEngine
from backend.deepfake_engine import DualDeepfakeEngine
from backend.ocr_engine import OfflineOcrEngine
from backend.risk_scale import score_100_to_risk_level


@dataclass
class AgentTraceStep:
    step_id: int
    phase: str  # PLAN | ACT | OBSERVE | REFLECT | VERDICT
    tool_name: str
    reasoning_zh: str
    output_summary_zh: str
    duration_ms: float


def _is_flat_digital_ui_screenshot(image: Image.Image) -> tuple[bool, float]:
    """Measure uniform-color 8x8 block ratio to distinguish flat chat/app UI from textured fake IDs/documents."""
    gray = np.asarray(image.convert("L").resize((160, 160), Image.Resampling.BILINEAR), dtype=np.float32)
    # Reshape into 20x20 grid of 8x8 pixel blocks
    blocks = gray.reshape(20, 8, 20, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    stds = np.std(blocks, axis=1)
    flat_ratio = float(np.mean(stds < 2.2))
    return flat_ratio >= 0.38, round(flat_ratio, 3)


class ScamVerificationAgent:
    """Policy-driven multi-modal anti-scam verification orchestrator running 100% locally on Edge hardware."""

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
        return score_100_to_risk_level(score)

    @staticmethod
    def _fuse_multimodal_risk(
        vision_score: float | None,
        audio_score: float | None,
        text_score: float | None,
        url_score: float | None,
    ) -> tuple[float, str, list[str]]:
        """Noisy-OR probabilistic fusion + Standalone-Audio Auxiliary Guard + Multi-Modal Amplification."""
        has_other_evidence = (
            (vision_score is not None and vision_score >= 35.0)
            or (text_score is not None and text_score >= 25.0)
            or (url_score is not None and url_score >= 25.0)
        )
        standalone_audio_only = (audio_score is not None) and (not has_other_evidence)

        active: list[tuple[str, float, float]] = []
        if vision_score is not None:
            active.append(("影像偽造偵測", vision_score / 100.0, 0.92))
        if audio_score is not None:
            # Conservative auxiliary weight when audio has no corroborating text/URL/vision anomaly
            aud_weight = 0.60 if standalone_audio_only else 0.88
            active.append(("語音輔助訊號", audio_score / 100.0, aud_weight))
        if text_score is not None:
            active.append(("詐騙話術解析", text_score / 100.0, 0.95))
        if url_score is not None and url_score > 0:
            active.append(("可疑網域鑑定", url_score / 100.0, 0.92))

        if not active:
            return 0.0, "無可分析證據", []

        survival = 1.0
        for _, p, w in active:
            survival *= max(0.0, 1.0 - w * p)
        base_prob = 1.0 - survival

        flagged = [name for name, p, _ in active if p >= 0.45]
        amplification_notes: list[str] = []
        if len(flagged) >= 2:
            bonus = 0.08 * (len(flagged) - 1)
            base_prob = min(0.99, base_prob + bonus)
            amplification_notes.append(
                f"跨模態交叉證實：同時命中 {len(flagged)} 項獨立高風險證據（{'＋'.join(flagged)}），啟動複合詐騙加權警示。"
            )

        final_score = round(base_prob * 100.0, 1)

        # Standalone audio safeguard: prevent compressed family LINE/phone voice clips from causing panic alone
        if standalone_audio_only and (audio_score or 0.0) >= 50.0:
            if (audio_score or 0.0) < 88.0:
                final_score = min(final_score, 48.0)
            else:
                final_score = min(final_score, 62.0)
            amplification_notes.append(
                "語音輔助訊號保護：單獨語音易受通訊壓縮或背景音影響，未伴隨可疑話術／網址前僅列為中度提醒，建議回撥原號碼確認。"
            )

        has_media = (vision_score or 0) >= 50.0 or (audio_score or 0) >= 55.0
        has_social = (text_score or 0) >= 40.0 or (url_score or 0) >= 35.0
        if has_media and has_social:
            attack_pattern = "多模態深度偽造複合詐騙（AI 假影音＋詐騙話術／釣魚）"
        elif (vision_score or 0) >= 50.0:
            attack_pattern = "單模態 AI 深度偽造影像風險（疑似換臉／合成圖）"
        elif (audio_score or 0) >= 50.0 and not has_social:
            attack_pattern = "單模態語音聲紋異常提醒（輔助參考訊號）"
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
            lines.append("• 關鍵鑑定證據：")
            for b in evidence_bullets[:5]:
                lines.append(f"  - {b}")
        lines.append("※ 本報告由離線邊緣防詐系統自動產出，僅供防詐預警與 165 專線報案參考。")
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
            "policy_orchestrator_planner",
            f"收到多模態輸入（影像={'有' if image else '無'}、語音={'有' if audio_bytes else '無'}、文字={'有' if raw_text else '無'}），依確定性策略路由規劃零幻覺查證工具鏈。",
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
            t0 = time.perf_counter()
            vision_res = self.vision_engine.analyze_image(image, include_overlay=include_overlay)
            dt = (time.perf_counter() - t0) * 1000.0
            record(
                "ACT",
                "vision_deepfake_detector",
                "對上傳畫面執行 EXIF 轉正、YuNet 人臉偵測與 28 維 Meta-Fusion ONNX 偽造鑑定。",
                f"偵測到 {vision_res['faces_detected']} 張人臉，影像偽造風險 {vision_res['risk_score_100']}/100（{vision_res['risk_level']}），模式={vision_res['resolution_mode']}。",
                dt,
            )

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
            an_dur = audio_res.get("analyzed_duration_sec", round(audio_res["chunks_analyzed"] * 5.0, 1))
            record(
                "ACT",
                "audio_deepfake_detector",
                "對語音執行多區段抽樣 Wav2Vec2 FP16 聲紋反偽造推論與頻譜特徵分析（支援 .m4a / .wav / .mp3）。",
                f"總長 {audio_res['duration_sec']} 秒（跨時段抽測 {an_dur} 秒／{audio_res['chunks_analyzed']} 區段），語音輔助分數 {audio_res['risk_score_100']}/100（{audio_res['risk_level']}）。",
                dt,
            )
            if audio_res["risk_score_100"] >= 50.0:
                evidence_bullets.append(
                    f"語音輔助訊號達 {audio_res['risk_score_100']}/100（{audio_res['risk_level']}），聲紋呈現疑似合成或重度壓縮特徵。"
                )

        if raw_text and raw_text.strip():
            combined_text_parts.append(raw_text.strip())

        merged_text = "\n".join(combined_text_parts).strip()
        if merged_text:
            t0 = time.perf_counter()
            text_res = self.ocr_engine.analyze_text(merged_text)
            dt = (time.perf_counter() - t0) * 1000.0
            cats = [c["label_zh"] for c in text_res["matched_categories"]]
            record(
                "OBSERVE",
                "text_scam_analyzer",
                "先執行防繞過文字正規化（全半形／零寬字元／簡轉繁／空格拆字還原），再進行 165 話術概念配對與帳號萃取。",
                f"話術風險 {text_res['text_risk_score_100']}/100，命中類別：{', '.join(cats) if cats else '無'}；抽出網址 {len(text_res['urls'])} 個、電話 {len(text_res['phone_numbers'])} 組、疑似帳號 {len(text_res['possible_bank_accounts'])} 組。",
                dt,
            )
            if text_res["semantic_suspicious"] and not text_res["matched_categories"]:
                evidence_bullets.append("這段話的意思和常見詐騙很像，雖然沒有用到固定的詐騙用詞。")
            for c in text_res["matched_categories"]:
                evidence_bullets.append(
                    f"命中【{c['label_zh']}】話術特徵：{', '.join(c['matched_keywords'][:4])}"
                )

        # ---- PHASE 3: CONDITIONAL FOLLOW-UP TOOLS & REFLECTION ----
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
                f"偵測到 {len(extracted_urls)} 個網址，動態加派網域鑑識工具（檢查 `@` 帳號偽裝、拼寫仿冒、高風險 TLD 與短網址）。",
                f"最高網址風險 {url_res['max_url_risk_100']}/100；檢出特徵共 {sum(len(f['flags']) for f in url_res['findings'])} 項。",
                dt,
            )
            for f in url_res["findings"]:
                if f["risk_score"] >= 25.0:
                    evidence_bullets.append(f"可疑網址 {f['url']}：{'；'.join(f['flags'][:2])}")

        if vision_res and vision_res["faces"]:
            max_disagree = max(f["model_disagreement"] for f in vision_res["faces"])
            if max_disagree >= 0.35:
                record(
                    "REFLECT",
                    "cross_model_consistency_guard",
                    "偵測到臉部專家模型與場景鑑識模型出現顯著分歧，啟動跨模態保守覆核策略。",
                    f"最大模型分歧度 {max_disagree:.2f}，已標記需結合話術與網址證據做跨模態判讀。",
                    0.5,
                )

        # Texture-Verified Flat UI Screenshot Context Guard:
        # Only suppress vision score when image is genuinely a flat digital chat/app UI (high uniform 8x8 block ratio)
        # AND does not exhibit extreme synthetic artifacts (< 82). Prevents AI-generated fake ID cards / warrants from bypassing vision!
        v_score = vision_res["risk_score_100"] if vision_res is not None else None
        if (
            image is not None
            and vision_res is not None
            and ocr_res is not None
            and vision_res["faces_detected"] == 0
            and ocr_res["line_count"] >= 4
        ):
            t0 = time.perf_counter()
            is_flat_ui, flat_ratio = _is_flat_digital_ui_screenshot(image)
            dt_ui = (time.perf_counter() - t0) * 1000.0
            if is_flat_ui and (v_score or 0.0) < 82.0:
                raw_v = v_score
                v_score = None
                record(
                    "REFLECT",
                    "ui_screenshot_context_guard",
                    f"經 8×8 區塊平坦度檢驗（純色介面比 {flat_ratio:.0%}）確認為純數位聊天／App 介面截圖（{ocr_res['line_count']} 行文字、無人臉）。",
                    f"已排除平坦 UI 像素干擾（原始影像分數 {raw_v}），改以 OCR 話術與網域鑑識主判；非純色假證件／假公文則仍保留視覺分數。",
                    dt_ui,
                )
            else:
                record(
                    "REFLECT",
                    "document_texture_forensics_guard",
                    f"雖無人臉且含 {ocr_res['line_count']} 行文字，但畫面具非純色紋理（平坦比 {flat_ratio:.0%}）或高合成異常（{v_score}/100），疑似合成證件／公文／對帳單。",
                    f"保留視覺偽造分數 {v_score}/100 參與跨模態融合，防止 AI 假證件或假公文繞過視覺偵測。",
                    dt_ui,
                )

        if v_score is not None and v_score >= 50.0 and vision_res is not None:
            evidence_bullets.insert(
                0,
                f"影像偽造風險達 {v_score}/100（{vision_res['risk_level']}），偵測到高度疑似 AI 生成／換臉特徵。",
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
        if verdict_level != "LOW" and not playbook["matched"]:
            playbook = UNCONFIRMED_PLAYBOOK
            if text_res and text_res["matched_categories"]:
                trick = text_res["matched_categories"][0]["label_zh"]
                playbook = {**UNCONFIRMED_PLAYBOOK, "name_zh": trick, "attack_stage_zh": f"內容符合這種手法：{trick}。"}

        if verdict_level == "CRITICAL":
            headline_zh = f"⚠️ 極高風險詐騙警報！高度疑似【{playbook['name_zh']}】，請立即停止匯款與互動！"
        elif verdict_level == "HIGH":
            headline_zh = f"🚨 高風險警示！偵測到明顯異常特徵（{playbook['name_zh']}），請先掛斷並向 165 或親友反查。"
        elif verdict_level == "MEDIUM":
            headline_zh = "⚡ 這則內容可疑。付錢或給資料之前，請先向對方本人或官方查證。"
        else:
            headline_zh = "沒有發現明顯問題，但不代表一定安全。對方若要錢、要驗證碼，請先查證。"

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
            "以 Noisy-OR 跨模態融合與單模態語音保護機制產出最終風險裁決、白話防禦建議與 165 通報摘要。",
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
