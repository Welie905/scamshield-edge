"""Fast Fetcher for v2.1 Cross-Dataset Commercial Benchmarks (Zero Overlap with eval1000).

1. FaceForensics++ Video Face-Swap Test Split (`subhan1501/fake-face-detection-dataset`, test split):
   - 300 Real YouTube video faces (label name has no `_`) + 300 Video Face-Swap Deepfakes (label name has `_`)
2. Expanded Modern AI Voice Benchmark (`garystafford/deepfake-audio-detection`, train split):
   - 300 Real YouTube voices + 300 Modern ElevenLabs / Polly / Kokoro / Hume AI clips = 600 clips
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FFPP_DIR = ROOT / "tests" / "samples" / "ffpp600"
AUD600_DIR = ROOT / "tests" / "samples" / "audio600"


def _fetch_json(url: str) -> dict:
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ScamShieldEdge-QA/2.1"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            time.sleep(1.0 + attempt)
    raise RuntimeError(f"Failed to fetch {url}")


def _download_one(url: str, dst: Path) -> bool:
    if dst.exists() and dst.stat().st_size > 256:
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ScamShieldEdge-QA/2.1"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            dst.write_bytes(resp.read())
        return dst.stat().st_size > 256
    except Exception:
        return False


def fetch_ffpp_600() -> None:
    FFPP_DIR.mkdir(parents=True, exist_ok=True)
    if len(list(FFPP_DIR.glob("real_*.jpg"))) >= 300 and len(list(FFPP_DIR.glob("fake_*.jpg"))) >= 300:
        print("[SKIP] ffpp600 already complete", flush=True)
        return

    print("=== Fetching FaceForensics++ Test Split (300 Real + 300 Video Face-Swap) ===", flush=True)
    ds = urllib.parse.quote("subhan1501/fake-face-detection-dataset")
    info = _fetch_json(f"https://datasets-server.huggingface.co/first-rows?dataset={ds}&config=default&split=test")
    label_names = info["features"][1]["type"]["names"]

    # Each actor block has ~33 frames; stride by 2100 across 66k rows -> hits both real & fake actors rapidly
    tasks: list[tuple[str, Path]] = []
    real_cnt = 0
    fake_cnt = 0
    for page_i, offset in enumerate(range(0, 65000, 1850)):
        if real_cnt >= 300 and fake_cnt >= 300:
            break
        try:
            page = _fetch_json(
                f"https://datasets-server.huggingface.co/rows?dataset={ds}&config=default&split=test&offset={offset}&length=100"
            )
        except Exception as exc:
            print(f"  [warn] offset={offset}: {exc}", flush=True)
            continue
        # Sample every 3rd frame inside each page to maximize distinct video actors
        for item in page.get("rows", [])[::2]:
            row = item["row"]
            lbl_name = label_names[int(row["label"])]
            is_fake = "_" in lbl_name
            src = row["image"]["src"]
            if is_fake and fake_cnt < 300:
                tasks.append((src, FFPP_DIR / f"fake_{fake_cnt:03d}_{lbl_name}.jpg"))
                fake_cnt += 1
            elif (not is_fake) and real_cnt < 300:
                tasks.append((src, FFPP_DIR / f"real_{real_cnt:03d}_{lbl_name}.jpg"))
                real_cnt += 1
            if real_cnt >= 300 and fake_cnt >= 300:
                break
        if (page_i + 1) % 4 == 0 or (real_cnt >= 300 and fake_cnt >= 300):
            print(f"  [ffpp index] page={page_i+1} real={real_cnt}/300 fake={fake_cnt}/300", flush=True)

    ok = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(_download_one, u, p) for u, p in tasks]
        for f in as_completed(futs):
            if f.result():
                ok += 1
    print(f"  -> Downloaded ffpp600: {ok}/{len(tasks)} files (real={real_cnt}, fake={fake_cnt})", flush=True)


def fetch_audio_600() -> None:
    AUD600_DIR.mkdir(parents=True, exist_ok=True)
    if len(list(AUD600_DIR.glob("real_*"))) >= 300 and len(list(AUD600_DIR.glob("fake_*"))) >= 300:
        print("[SKIP] audio600 already complete", flush=True)
        return

    print("=== Fetching Expanded Audio Benchmark (300 Real YouTube + 300 Modern AI Voice) ===", flush=True)
    ds = urllib.parse.quote("garystafford/deepfake-audio-detection")
    tasks: list[tuple[str, Path]] = []
    real_cnt = 0
    fake_cnt = 0
    # Scan from both ends (real starts early, fake spans later rows)
    offsets = [0, 100, 200, 300, 400, 1000, 1100, 1200, 1300, 1400, 1500, 1600, 500, 600, 700, 800, 900]
    for offset in offsets:
        if real_cnt >= 300 and fake_cnt >= 300:
            break
        try:
            page = _fetch_json(
                f"https://datasets-server.huggingface.co/rows?dataset={ds}&config=default&split=train&offset={offset}&length=100"
            )
        except Exception as exc:
            print(f"  [warn] audio offset={offset}: {exc}", flush=True)
            continue
        for item in page.get("rows", []):
            row = item["row"]
            lbl = int(row["label"])  # 0=real, 1=fake
            aud = row["audio"][0] if isinstance(row["audio"], list) else row["audio"]
            src = aud["src"]
            ext = ".wav" if ".wav" in src.lower() else ".flac"
            if lbl == 0 and real_cnt < 300:
                tasks.append((src, AUD600_DIR / f"real_{real_cnt:03d}{ext}"))
                real_cnt += 1
            elif lbl == 1 and fake_cnt < 300:
                tasks.append((src, AUD600_DIR / f"fake_{fake_cnt:03d}{ext}"))
                fake_cnt += 1
            if real_cnt >= 300 and fake_cnt >= 300:
                break
        print(f"  [audio index] offset={offset} real={real_cnt}/300 fake={fake_cnt}/300", flush=True)

    ok = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_download_one, u, p) for u, p in tasks]
        for f in as_completed(futs):
            if f.result():
                ok += 1
    print(f"  -> Downloaded audio600: {ok}/{len(tasks)} clips (real={real_cnt}, fake={fake_cnt})", flush=True)


def main() -> None:
    fetch_ffpp_600()
    fetch_audio_600()


if __name__ == "__main__":
    main()
