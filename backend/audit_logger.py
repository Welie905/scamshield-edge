"""Structured JSONL audit logger for commercial deployment traceability & incident review."""

from __future__ import annotations

import datetime
import json
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = ROOT / "logs" / "audit_log.jsonl"
_LOCK = threading.Lock()


def log_investigation_event(
    source: str,
    verdict: dict,
    modality_scores: dict,
    latency_ms: float,
    vram_mb: float,
) -> None:
    """Append a privacy-preserving structured audit entry (no raw images/audio stored)."""
    entry = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source": source,
        "risk_score_100": verdict.get("final_risk_score_100"),
        "risk_level": verdict.get("risk_level"),
        "playbook_id": verdict.get("playbook", {}).get("playbook_id"),
        "attack_pattern": verdict.get("attack_pattern_zh"),
        "modality_scores": modality_scores,
        "latency_ms": latency_ms,
        "vram_mb": vram_mb,
    }
    with _LOCK:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
