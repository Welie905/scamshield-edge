"""Structured JSONL audit logger for commercial deployment traceability & incident review."""

from __future__ import annotations

import csv
import datetime
import io
import json
import threading
from pathlib import Path

from backend.paths import LOGS_DIR

LOG_PATH = LOGS_DIR / "audit_log.jsonl"
_LOCK = threading.Lock()


def _sanitize_label(text: str, max_len: int = 120) -> str:
    cleaned = "".join(ch if ch.isprintable() else " " for ch in (text or "")).strip()
    return cleaned[:max_len]


def _csv_safe_cell(val: object) -> object:
    if isinstance(val, str) and val and val[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + val
    return val


def log_investigation_event(
    source: str,
    verdict: dict,
    modality_scores: dict,
    latency_ms: float,
    vram_mb: float,
    input_label: str = "",
) -> None:
    """Append a privacy-preserving structured audit entry (no raw images/audio stored)."""
    entry = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source": _sanitize_label(source, 48),
        "input_label": _sanitize_label(input_label or source, 120),
        "risk_score_100": verdict.get("final_risk_score_100"),
        "risk_level": verdict.get("risk_level"),
        "playbook_id": verdict.get("playbook", {}).get("playbook_id"),
        "playbook_name_zh": verdict.get("playbook", {}).get("name_zh", ""),
        "attack_pattern": verdict.get("attack_pattern_zh"),
        "modality_scores": modality_scores,
        "latency_ms": latency_ms,
        "vram_mb": vram_mb,
    }
    with _LOCK:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def read_recent_events(limit: int = 50) -> list[dict]:
    with _LOCK:
        if not LOG_PATH.exists():
            return []
        lines = LOG_PATH.read_text(encoding="utf-8").splitlines()
    events = [json.loads(ln) for ln in lines[-limit:] if ln.strip()]
    return list(reversed(events))


def clear_audit_log() -> int:
    with _LOCK:
        if not LOG_PATH.exists():
            return 0
        count = len([ln for ln in LOG_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()])
        LOG_PATH.write_text("", encoding="utf-8")
        return count


def export_audit_csv() -> str:
    events = read_recent_events(limit=1000)
    buf = io.StringIO()
    # UTF-8 BOM for clean Excel Traditional Chinese opening
    buf.write("\ufeff")
    writer = csv.writer(buf)
    writer.writerow([
        "檢測時間 (UTC)", "來源／檔名", "綜合風險分數", "風險等級",
        "命中劇本編號", "劇本名稱", "影像分數", "語音分數", "話術分數", "網址分數",
        "耗時 (ms)", "VRAM (MB)",
    ])
    for ev in events:
        ms = ev.get("modality_scores", {})
        row = [
            ev.get("timestamp_utc", ""),
            ev.get("input_label") or ev.get("source", ""),
            ev.get("risk_score_100", ""),
            ev.get("risk_level", ""),
            ev.get("playbook_id", ""),
            ev.get("playbook_name_zh", ""),
            ms.get("vision_risk_100", ""),
            ms.get("audio_risk_100", ""),
            ms.get("text_risk_100", ""),
            ms.get("url_risk_100", ""),
            ev.get("latency_ms", ""),
            ev.get("vram_mb", ""),
        ]
        writer.writerow([_csv_safe_cell(c) for c in row])
    return buf.getvalue()
