"""Fetch Multi-Domain 10,700+ Sample Verification & Expression-Hardening Datasets (v2.2).

Reuses already-cached samples to minimize bandwidth & disk usage:
1. `rafdb_expr_2000`: 2,000 real in-the-wild expressive human faces from `deanngkl/raf-db-7emotions`
   (anger, disgust, fear, happiness, sadness, surprise, neutral) -> 500 train hard-negatives + 1,500 blind test!
2. `eval_holdout_3000`: 3,000 unseen disjoint faces (1,500 Fake offsets 1000..2499 + 1,500 Real offsets 185000..186499)
3. `audio1200`: 1,200 real YouTube vs Modern ElevenLabs/Polly/Kokoro/Hume AI audio clips (600 Real + 600 Fake)
"""

from __future__ import annotations

import json
import shutil
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "tests" / "samples"


def _fetch_json(url: str) -> dict:
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ScamShieldEdge-QA/2.2"})
            with urllib.request.urlopen(req, timeout=25) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"Failed to fetch {url}")


def _dl(url: str, dst: Path) -> bool:
    if dst.exists() and dst.stat().st_size > 256:
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ScamShieldEdge-QA/2.2"})
        with urllib.request.urlopen(req, timeout=20) as r:
            dst.write_bytes(r.read())
        return dst.stat().st_size > 256
    except Exception:
        return False


def fetch_rafdb_2000() -> None:
    out_dir = SAMPLES / "rafdb_expr_2000"
    out_dir.mkdir(parents=True, exist_ok=True)
    if len(list(out_dir.glob("*.jpg"))) >= 2000:
        print("[SKIP] rafdb_expr_2000 already complete", flush=True)
        return

    print("=== 1/3 Fetching 2,000 Real Expressive Human Faces (RAF-DB 7 Emotions) ===", flush=True)
    ds = urllib.parse.quote("deanngkl/raf-db-7emotions")
    em_names = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]
    tasks: list[tuple[str, Path]] = []
    idx = 0
    # Sample 20 pages of 100 spread across the 20,471 rows
    for off in range(0, 20000, 1000):
        if idx >= 2000:
            break
        page = _fetch_json(f"https://datasets-server.huggingface.co/rows?dataset={ds}&config=default&split=train&offset={off}&length=100")
        for item in page.get("rows", []):
            row = item["row"]
            em = em_names[int(row["label"])]
            split_tag = "train" if idx < 500 else "test"
            tasks.append((row["image"]["src"], out_dir / f"{split_tag}_{idx:04d}_{em}.jpg"))
            idx += 1
            if idx >= 2000:
                break

    ok = 0
    with ThreadPoolExecutor(max_workers=20) as ex:
        for f in as_completed([ex.submit(_dl, u, p) for u, p in tasks]):
            if f.result():
                ok += 1
    print(f"  -> rafdb_expr_2000 ready: {ok}/{len(tasks)} real expressive faces", flush=True)


def fetch_holdout_3000() -> None:
    out_dir = SAMPLES / "eval_holdout_3000"
    out_dir.mkdir(parents=True, exist_ok=True)
    if len(list(out_dir.glob("fake_*.jpg"))) >= 1500 and len(list(out_dir.glob("real_*.jpg"))) >= 1500:
        print("[SKIP] eval_holdout_3000 already complete", flush=True)
        return

    print("=== 2/3 Fetching 3,000 Unseen Held-Out Faces (1,500 Fake + 1,500 Real) ===", flush=True)
    # Copy existing eval_holdout_1000 (offsets 1000..1499 & 185000..185499) first to save 1,000 downloads
    prev = SAMPLES / "eval_holdout_1000"
    if prev.exists():
        for p in prev.glob("*.jpg"):
            # Rename 3-digit to 4-digit index cleanly
            parts = p.stem.split("_")
            dst = out_dir / f"{parts[0]}_{int(parts[1]):04d}_{parts[2]}.jpg"
            if not dst.exists():
                shutil.copy2(p, dst)

    ds = urllib.parse.quote("Hemg/deepfake-and-real-images")
    tasks: list[tuple[str, Path]] = []

    # Fake offsets 1500..2499 -> indices 500..1499
    f_idx = 500
    for off in range(1500, 2500, 100):
        page = _fetch_json(f"https://datasets-server.huggingface.co/rows?dataset={ds}&config=default&split=train&offset={off}&length=100")
        for item in page.get("rows", []):
            row = item["row"]
            if int(row["label"]) == 0 and f_idx < 1500:
                tasks.append((row["image"]["src"], out_dir / f"fake_{f_idx:04d}_lbl0.jpg"))
                f_idx += 1

    # Real offsets 185500..186499 -> indices 500..1499
    r_idx = 500
    for off in range(185500, 186500, 100):
        page = _fetch_json(f"https://datasets-server.huggingface.co/rows?dataset={ds}&config=default&split=train&offset={off}&length=100")
        for item in page.get("rows", []):
            row = item["row"]
            if int(row["label"]) == 1 and r_idx < 1500:
                tasks.append((row["image"]["src"], out_dir / f"real_{r_idx:04d}_lbl1.jpg"))
                r_idx += 1

    ok = 0
    with ThreadPoolExecutor(max_workers=20) as ex:
        for f in as_completed([ex.submit(_dl, u, p) for u, p in tasks]):
            if f.result():
                ok += 1
    tot_f = len(list(out_dir.glob("fake_*.jpg")))
    tot_r = len(list(out_dir.glob("real_*.jpg")))
    print(f"  -> eval_holdout_3000 ready: fake={tot_f}, real={tot_r} (newly downloaded {ok})", flush=True)


def fetch_audio_1200() -> None:
    out_dir = SAMPLES / "audio1200"
    out_dir.mkdir(parents=True, exist_ok=True)
    if len(list(out_dir.glob("real_*"))) >= 600 and len(list(out_dir.glob("fake_*"))) >= 600:
        print("[SKIP] audio1200 already complete", flush=True)
        return

    print("=== 3/3 Fetching 1,200 Real YouTube vs Modern AI Audio Clips (600 Real + 600 Fake) ===", flush=True)
    ds = urllib.parse.quote("garystafford/deepfake-audio-detection")
    tasks: list[tuple[str, Path]] = []
    real_c = 0
    fake_c = 0
    for off in range(0, 1866, 100):
        if real_c >= 600 and fake_c >= 600:
            break
        page = _fetch_json(f"https://datasets-server.huggingface.co/rows?dataset={ds}&config=default&split=train&offset={off}&length=100")
        for item in page.get("rows", []):
            row = item["row"]
            lbl = int(row["label"])  # 0=real, 1=fake
            aud = row["audio"][0] if isinstance(row["audio"], list) else row["audio"]
            src = aud["src"]
            ext = ".wav" if ".wav" in src.lower() else ".flac"
            if lbl == 0 and real_c < 600:
                tasks.append((src, out_dir / f"real_{real_c:04d}{ext}"))
                real_c += 1
            elif lbl == 1 and fake_c < 600:
                tasks.append((src, out_dir / f"fake_{fake_c:04d}{ext}"))
                fake_c += 1
            if real_c >= 600 and fake_c >= 600:
                break

    ok = 0
    with ThreadPoolExecutor(max_workers=14) as ex:
        for f in as_completed([ex.submit(_dl, u, p) for u, p in tasks]):
            if f.result():
                ok += 1
    print(f"  -> audio1200 ready: {ok}/{len(tasks)} (real={real_c}, fake={fake_c})", flush=True)


def main() -> None:
    fetch_rafdb_2000()
    fetch_holdout_3000()
    fetch_audio_1200()


if __name__ == "__main__":
    main()
