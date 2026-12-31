"""Score the locked exam (benchmarks/text_exam): keyword rules + URL check alone, then with the meaning model."""

import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.text_semantic import TextSemanticEngine  # noqa: E402
from scripts.eval_independent_tw165 import score_case  # noqa: E402


def main() -> None:
    engine = TextSemanticEngine(ROOT / "models" / "text_semantic")
    report: dict = {"note": "Hand-written messages based on scam types in 165dashboard.tw cases, locked before training."}
    timings, missed, false_alarms, by_type = [], [], [], {}
    for kind in ("scam", "legit"):
        rows = (ROOT / "benchmarks" / "text_exam" / f"{kind}.txt").read_text(encoding="utf-8").splitlines()
        rules_hits = combined_hits = 0
        totals, hits = Counter(), Counter()
        for tag, text in (r.split("|", 1) for r in rows):
            by_rules = score_case(text)[0] >= 25
            t0 = time.perf_counter()
            by_meaning = engine.is_suspicious(text)
            timings.append((time.perf_counter() - t0) * 1000)
            flagged = by_rules or by_meaning
            rules_hits += by_rules
            combined_hits += flagged
            totals[tag] += 1
            hits[tag] += flagged
            if kind == "scam" and not flagged:
                missed.append(text)
            if kind == "legit" and flagged:
                false_alarms.append(text)
        report[kind] = {"total": len(rows), "flagged_rules_only": rules_hits, "flagged_with_meaning_model": combined_hits}
        if kind == "scam":
            by_type = {t: f"{hits[t]}/{n}" for t, n in totals.items()}
    timings.sort()
    report |= {
        "median_ms": round(timings[len(timings) // 2], 1),
        "p95_ms": round(timings[int(len(timings) * 0.95)], 1),
        "caught_by_type": by_type,
        "missed": missed,
        "false_alarms": false_alarms,
    }
    (ROOT / "benchmarks" / "text_exam_result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "missed"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
