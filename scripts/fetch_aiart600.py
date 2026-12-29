"""Fetch 600 Unseen Modern AI-Generated vs Real Images (300 AI + 300 Real) from Hemg/AI-Generated-vs-Real-Images-Datasets."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "tests" / "samples" / "aiart600"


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
    if len(list(OUT_DIR.glob("ai_*.jpg"))) >= 300 and len(list(OUT_DIR.glob("real_*.jpg"))) >= 300:
        print("[SKIP] aiart600 already complete")
        return

    ds = urllib.parse.quote("Hemg/AI-Generated-vs-Real-Images-Datasets")
    tasks: list[tuple[str, Path]] = []
    ai_c = 0
    real_c = 0
    # label 0=AiArtData, 1=RealArt; sample across diverse offsets
    for off in [0, 500, 1500, 3000, 80000, 90000, 100000, 110000, 120000, 140000, 50000, 60000, 70000]:
        if ai_c >= 300 and real_c >= 300:
            break
        try:
            page = _fetch_json(
                f"https://datasets-server.huggingface.co/rows?dataset={ds}&config=default&split=train&offset={off}&length=100"
            )
        except Exception:
            continue
        for item in page.get("rows", []):
            row = item["row"]
            lbl = int(row["label"])
            src = row["image"]["src"]
            if lbl == 0 and ai_c < 300:
                tasks.append((src, OUT_DIR / f"ai_{ai_c:03d}.jpg"))
                ai_c += 1
            elif lbl == 1 and real_c < 300:
                tasks.append((src, OUT_DIR / f"real_{real_c:03d}.jpg"))
                real_c += 1
            if ai_c >= 300 and real_c >= 300:
                break
        print(f"  [aiart index] off={off} ai={ai_c}/300 real={real_c}/300", flush=True)

    ok = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        for f in as_completed([ex.submit(_dl, u, p) for u, p in tasks]):
            if f.result():
                ok += 1
    print(f"Downloaded aiart600: {ok}/{len(tasks)} (ai={ai_c}, real={real_c})", flush=True)


if __name__ == "__main__":
    main()
