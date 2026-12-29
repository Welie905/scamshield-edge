"""Fetch 1,000 Completely Held-Out Disjoint Faces (`eval_holdout_1000`: 500 Fake + 500 Real).

Guaranteed ZERO overlap with `eval1000` (which used offsets 0..499 and 181000..181499):
- Fake (lbl 0): offsets 10000..10499
- Real (lbl 1): offsets 185000..185499
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "tests" / "samples" / "eval_holdout_1000"


def _fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "ScamShieldEdge-QA/2.1"})
    with urllib.request.urlopen(req, timeout=25) as r:
        return json.loads(r.read().decode("utf-8"))


def _dl(url: str, dst: Path) -> bool:
    if dst.exists() and dst.stat().st_size > 256:
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ScamShieldEdge-QA/2.1"})
        with urllib.request.urlopen(req, timeout=20) as r:
            dst.write_bytes(r.read())
        return dst.stat().st_size > 256
    except Exception:
        return False


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if len(list(OUT_DIR.glob("fake_*.jpg"))) >= 500 and len(list(OUT_DIR.glob("real_*.jpg"))) >= 500:
        print("[SKIP] eval_holdout_1000 already complete")
        return

    ds = urllib.parse.quote("Hemg/deepfake-and-real-images")
    tasks: list[tuple[str, Path]] = []
    # 500 Fake from offsets 1000..1499 (completely disjoint from eval1000's 0..499!)
    f_idx = 0
    for off in range(1000, 1500, 100):
        page = _fetch_json(f"https://datasets-server.huggingface.co/rows?dataset={ds}&config=default&split=train&offset={off}&length=100")
        for item in page.get("rows", []):
            row = item["row"]
            if int(row["label"]) == 0 and f_idx < 500:
                tasks.append((row["image"]["src"], OUT_DIR / f"fake_{f_idx:03d}_lbl0.jpg"))
                f_idx += 1

    # 500 Real from offsets 185000..185499 (completely disjoint from eval1000's 181000..181499!)
    r_idx = 0
    for off in range(185000, 185500, 100):
        page = _fetch_json(f"https://datasets-server.huggingface.co/rows?dataset={ds}&config=default&split=train&offset={off}&length=100")
        for item in page.get("rows", []):
            row = item["row"]
            if int(row["label"]) == 1 and r_idx < 500:
                tasks.append((row["image"]["src"], OUT_DIR / f"real_{r_idx:03d}_lbl1.jpg"))
                r_idx += 1

    ok = 0
    with ThreadPoolExecutor(max_workers=18) as ex:
        for f in as_completed([ex.submit(_dl, u, p) for u, p in tasks]):
            if f.result():
                ok += 1
    print(f"Downloaded eval_holdout_1000: {ok}/{len(tasks)} (fake={f_idx}, real={r_idx})", flush=True)


if __name__ == "__main__":
    main()
