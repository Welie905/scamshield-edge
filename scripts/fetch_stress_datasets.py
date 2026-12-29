"""Fetch real public multimodal test suites for commercial-grade 1,400+ stress testing.

1. Vision (1,000 disjoint faces): Hemg/deepfake-and-real-images (500 Fake + 500 Real)
2. Audio (200 real vs AI voice clips): garystafford/deepfake-audio-detection (ElevenLabs/Polly/Kokoro/Hume/YouTube)
   with automatic fallback to XMAD / ASVspoof2019 if needed.
"""

from __future__ import annotations

import concurrent.futures
import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "tests" / "samples"
UA = {"User-Agent": "ScamShieldEdge-QA/1.0"}


def _get_json(url: str, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _download_one(item: tuple[str, Path]) -> bool:
    url, dest = item
    if dest.exists() and dest.stat().st_size > 256:
        return True
    try:
        req = urllib.request.Request(url, headers=UA)
        with urllib.request.urlopen(req, timeout=25) as r:
            dest.write_bytes(r.read())
        return True
    except Exception:
        return False


def fetch_vision_1000() -> int:
    out = SAMPLES_DIR / "eval1000"
    out.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, Path]] = []

    # Offsets 500..999 (Fake, lbl=0) and 170000..170499 (Real, lbl=1) — completely disjoint from W2/W6!
    for tag, base_off in (("fake", 500), ("real", 170000)):
        for batch in range(0, 500, 100):
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=Hemg/deepfake-and-real-images&config=default&split=train"
                f"&offset={base_off + batch}&length=100"
            )
            data = _get_json(url)
            for i, rw in enumerate(data.get("rows", [])):
                idx = batch + i
                lbl = rw["row"]["label"]
                src = rw["row"]["image"]["src"]
                p = out / f"{tag}_{idx:03d}_lbl{lbl}.jpg"
                jobs.append((src, p))

    with concurrent.futures.ThreadPoolExecutor(max_workers=14) as ex:
        ok = sum(ex.map(_download_one, jobs))
    total = len(list(out.glob("*.jpg")))
    print(f"[VISION] eval1000 ready: {total} files ({ok}/{len(jobs)} verified)")
    return total


def _inspect_audio_dataset(ds: str) -> tuple[str, str, int, list[dict]] | None:
    try:
        splits_url = f"https://datasets-server.huggingface.co/splits?dataset={urllib.parse.quote(ds)}"
        sp = _get_json(splits_url, timeout=15)
        splits = sp.get("splits", [])
        if not splits:
            return None
        # Prefer test/validation/train split
        chosen = splits[0]
        for s in splits:
            if s["split"] in ("test", "validation", "eval", "train"):
                chosen = s
                if s["split"] == "test":
                    break
        cfg, split = chosen["config"], chosen["split"]
        rows_url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={urllib.parse.quote(ds)}&config={urllib.parse.quote(cfg)}"
            f"&split={urllib.parse.quote(split)}&offset=0&length=5"
        )
        sample = _get_json(rows_url, timeout=20)
        return cfg, split, int(sample.get("num_rows_total", 0)), sample.get("features", [])
    except Exception as exc:
        print(f"  [skip audio ds] {ds}: {exc}")
        return None


def fetch_audio_200() -> int:
    out = SAMPLES_DIR / "audio200"
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "manifest.json"
    if meta_path.exists():
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if len(existing.get("items", [])) >= 180:
            print(f"[AUDIO] Reusing cached audio200: {len(existing['items'])} clips")
            return len(existing["items"])

    candidates = [
        "garystafford/deepfake-audio-detection",
        "LanceaKing/asvspoof2019",
        "mueller91/human-perception-audio-deepfake-2026",
        "SpeechAntiSpoofingBenchmarks/XMAD",
    ]

    for ds in candidates:
        info = _inspect_audio_dataset(ds)
        if not info:
            continue
        cfg, split, total_rows, features = info
        print(f"[AUDIO] Probing {ds} ({cfg}/{split}, {total_rows} rows) features={[f['name'] for f in features]}")

        # Identify audio column and label column
        audio_col = None
        label_col = None
        label_names = None
        for f in features:
            ftype = f.get("type", {})
            if isinstance(ftype, dict) and ftype.get("_type") == "Audio":
                audio_col = f["name"]
            if f["name"].lower() in ("label", "is_fake", "class", "target", "spoof", "real_or_fake"):
                label_col = f["name"]
                if isinstance(ftype, dict) and "names" in ftype:
                    label_names = ftype["names"]

        if not audio_col or not label_col:
            print(f"  Could not resolve audio_col={audio_col}, label_col={label_col}")
            continue

        # Sample evenly across the dataset (start, middle, end) to collect up to 100 real + 100 fake
        real_items: list[dict] = []
        fake_items: list[dict] = []

        step_offsets = sorted(
            set(
                [0, 100, 200]
                + [max(0, total_rows // 4), max(0, total_rows // 2), max(0, (3 * total_rows) // 4)]
                + [max(0, total_rows - 200), max(0, total_rows - 100)]
            )
        )

        for off in step_offsets:
            if len(real_items) >= 100 and len(fake_items) >= 100:
                break
            url = (
                f"https://datasets-server.huggingface.co/rows"
                f"?dataset={urllib.parse.quote(ds)}&config={urllib.parse.quote(cfg)}"
                f"&split={urllib.parse.quote(split)}&offset={off}&length=100"
            )
            try:
                data = _get_json(url, timeout=25)
            except Exception:
                continue

            for rw in data.get("rows", []):
                row = rw["row"]
                aud_list = row.get(audio_col)
                if isinstance(aud_list, list) and aud_list:
                    src = aud_list[0].get("src")
                elif isinstance(aud_list, dict):
                    src = aud_list.get("src")
                else:
                    src = None
                if not src:
                    continue

                raw_lbl = row.get(label_col)
                lbl_str = (
                    str(label_names[raw_lbl]).lower()
                    if (label_names and isinstance(raw_lbl, int) and 0 <= raw_lbl < len(label_names))
                    else str(raw_lbl).lower()
                )
                # Classify ground truth label
                if any(k in lbl_str for k in ("fake", "spoof", "ai", "synth", "deepfake", "generated")):
                    is_fake = True
                elif any(k in lbl_str for k in ("real", "bonafide", "human", "genuine", "authentic")):
                    is_fake = False
                elif lbl_str in ("0", "1"):
                    # Fallback if numeric without names: skip unless known
                    continue
                else:
                    continue

                entry = {
                    "row_idx": rw.get("row_idx"),
                    "src": src,
                    "raw_label": lbl_str,
                    "is_fake": is_fake,
                }
                if is_fake and len(fake_items) < 100:
                    fake_items.append(entry)
                elif (not is_fake) and len(real_items) < 100:
                    real_items.append(entry)

        if len(real_items) >= 40 and len(fake_items) >= 40:
            selected = real_items + fake_items
            jobs = []
            manifest_items = []
            for idx, item in enumerate(selected):
                tag = "fake" if item["is_fake"] else "real"
                # Infer extension from URL path
                ext = ".wav"
                low_src = item["src"].lower().split("?")[0]
                for cand_ext in (".flac", ".wav", ".ogg", ".mp3"):
                    if low_src.endswith(cand_ext):
                        ext = cand_ext
                        break
                dest = out / f"{tag}_{idx:03d}{ext}"
                jobs.append((item["src"], dest))
                manifest_items.append(
                    {
                        "file": dest.name,
                        "is_fake": item["is_fake"],
                        "raw_label": item["raw_label"],
                    }
                )

            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
                results = list(ex.map(_download_one, jobs))

            kept = [m for m, ok in zip(manifest_items, results) if ok]
            meta_path.write_text(
                json.dumps(
                    {
                        "dataset": ds,
                        "config": cfg,
                        "split": split,
                        "real_count": sum(1 for m in kept if not m["is_fake"]),
                        "fake_count": sum(1 for m in kept if m["is_fake"]),
                        "items": kept,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(
                f"[AUDIO] Downloaded {len(kept)} real/AI clips from {ds} "
                f"(Real={sum(1 for m in kept if not m['is_fake'])}, Fake={sum(1 for m in kept if m['is_fake'])})"
            )
            return len(kept)

    print("[AUDIO] Warning: could not download sufficient audio clips from candidates.")
    return 0


def main() -> None:
    fetch_vision_1000()
    fetch_audio_200()


if __name__ == "__main__":
    main()
