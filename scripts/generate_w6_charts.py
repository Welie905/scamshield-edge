"""v2.2 Championship Chart Generator: 300-DPI Traditional Chinese charts backed by 10,300 real multi-domain inferences."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmarks"
OUT_DIR = ROOT / "docs" / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BG = "#ffffff"
TEXT = "#111827"
MUTED = "#4b5563"
BLUE = "#0284c7"
TEAL = "#059669"
AMBER = "#d97706"
SLATE = "#64748b"


def make_chart_1_quantization(w2: dict) -> Path:
    rows = [r for r in w2["results"] if r["model_dir"] == "community_forensics" and not r.get("error")]
    labels = ["FP32\n(CPU)", "FP32\n(RTX 3050)", "FP16 量化\n(RTX 3050)", "INT8 量化\n(RTX 3050)"]
    sizes = [r["size_mb"] for r in rows]
    latencies = [r["avg_latency_ms"] for r in rows]
    vrams = [r["vram_delta_mb"] for r in rows]
    colors = [SLATE, BLUE, TEAL, AMBER]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.1), dpi=300)
    fig.patch.set_facecolor(BG)

    bars = axes[0].bar(labels, sizes, color=colors, width=0.58)
    axes[0].set_title("模型檔案體積 (MB) ↓ 越小越好", fontsize=11, fontweight="bold", color=TEXT, pad=10)
    axes[0].set_ylabel("MB", color=MUTED)
    axes[0].set_ylim(0, max(sizes) * 1.22)
    for b, val in zip(bars, sizes):
        axes[0].text(b.get_x() + b.get_width() / 2, val + 3, f"{val:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    bars = axes[1].bar(labels, latencies, color=colors, width=0.58)
    axes[1].set_title("單張推論延遲 (ms) ↓ 越低越快", fontsize=11, fontweight="bold", color=TEXT, pad=10)
    axes[1].set_ylabel("ms", color=MUTED)
    axes[1].set_ylim(0, max(latencies) * 1.22)
    for b, val in zip(bars, latencies):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 5, f"{val:.1f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold")

    bars = axes[2].bar(labels, vrams, color=colors, width=0.58)
    axes[2].set_title("RTX 3050 顯存增量 (MB) ↓ 越省越好", fontsize=11, fontweight="bold", color=TEXT, pad=10)
    axes[2].set_ylabel("MB", color=MUTED)
    axes[2].set_ylim(0, max(vrams) * 1.25)
    for b, val in zip(bars, vrams):
        axes[2].text(b.get_x() + b.get_width() / 2, val + 4, f"+{val:.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.tick_params(axis="x", labelsize=8.5)

    fig.suptitle("ScamShield Edge — RTX 3050 4GB 離線輕量化實測對比（CommunityForensics ViT-Small）", fontsize=12.0, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = OUT_DIR / "chart_1_quantization_tradeoff.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def _style(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)


def _label_bars(ax, bars, fontsize: float = 9.0) -> None:
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=fontsize, fontweight="bold")


def make_chart_2_catch_and_false_alarm(v22: dict, aud1200: dict, exam: dict) -> Path:
    h3 = v22["holdout_3000_blind"]
    ex = v22["expressive_real_blind_1500"]
    aud = aud1200["direct_metrics"]
    scam, legit = exam["scam"], exam["legit"]

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.5), dpi=300, gridspec_kw={"width_ratios": [1, 1.7]})
    fig.patch.set_facecolor(BG)

    stages = ["上游原始模型", "初版融合模型", "加入表情\n負樣本後"]
    values = [ex["raw_v2_fpr_pct"], ex["before_v20_fpr_pct"], ex["after_v22_fpr_pct"]]
    _label_bars(axes[0], axes[0].bar(stages, values, width=0.55, color=[SLATE, AMBER, TEAL]))
    axes[0].set_ylim(0, 114)
    axes[0].set_ylabel("真人被誤判為假臉的比例 (%)", color=MUTED)
    axes[0].set_title("1,500 張真人表情照的誤報率（RAF-DB，越低越好）", fontsize=10.4, fontweight="bold", pad=10)
    _style(axes[0])

    cats = ["假臉圖片\n（同資料集 3,000 張）", "AI 語音\n（1,200 段）", "詐騙訊息：只靠規則\n（302 則）", "詐騙訊息：加語意模型\n（302 則）"]
    caught = [h3["recall_pct"], aud["recall_pct"]]
    alarms = [h3["fpr_pct"], aud["fpr_pct"]]
    for key in ("flagged_rules_only", "flagged_with_meaning_model"):
        caught.append(scam[key] / scam["total"] * 100)
        alarms.append(legit[key] / legit["total"] * 100)
    x = np.arange(len(cats))
    w = 0.36
    _label_bars(axes[1], axes[1].bar(x - w / 2, caught, width=w, label="抓到率（越高越好）", color=BLUE))
    _label_bars(axes[1], axes[1].bar(x + w / 2, alarms, width=w, label="誤報率（越低越好）", color=AMBER))
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cats, fontsize=8.6)
    axes[1].set_ylim(0, 122)
    axes[1].set_title("各項偵測的抓到率與誤報率", fontsize=10.4, fontweight="bold", pad=10)
    axes[1].legend(loc="upper right", ncol=2, fontsize=8.4, framealpha=0.95)
    _style(axes[1])

    plt.tight_layout()
    out = OUT_DIR / "chart_2_confusion_and_metrics.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_chart_3_vram_and_exam(memory: dict, exam: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=300)
    fig.patch.set_facecolor(BG)

    used = memory["gpu_mode"]["vram_app_mb"]
    total = memory["gpu_mode"]["vram_total_mb"]
    free = total - used
    axes[0].pie(
        [used, free],
        labels=[f"ScamShield Edge\n{used:.0f} MB ({used/total*100:.1f}%)", f"其餘顯存\n{free:.0f} MB ({free/total*100:.1f}%)"],
        colors=[BLUE, "#e2e8f0"],
        startangle=140,
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 9.3, "fontweight": "bold"},
    )
    axes[0].text(0, 0, "RTX 3050\n4 GB VRAM", ha="center", va="center", fontsize=9.6, fontweight="bold", color=TEXT)
    axes[0].set_title("全系統顯示記憶體用量", fontsize=10.8, fontweight="bold", pad=10)

    # Types with at least 10 messages; smaller groups are too few to show as a percentage.
    types = []
    for name, ratio in exam["caught_by_type"].items():
        hit, n = map(int, ratio.split("/"))
        if n >= 10:
            types.append((hit / n * 100, name, n))
    types.sort(reverse=True)
    bars = axes[1].bar([f"{name}\n({n} 則)" for _, name, n in types], [v for v, _, _ in types], width=0.6, color=TEAL)
    _label_bars(axes[1], bars, 8.6)
    axes[1].set_ylim(0, 114)
    axes[1].set_ylabel("抓到率 (%)", color=MUTED)
    axes[1].set_title("訓練前鎖定考題：各類詐騙訊息抓到率", fontsize=10.8, fontweight="bold", pad=10)
    _style(axes[1])

    plt.tight_layout()
    out = OUT_DIR / "chart_3_vram_and_agent.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    w2 = json.loads((BENCH_DIR / "w2_vision_benchmark.json").read_text(encoding="utf-8"))
    memory = json.loads((BENCH_DIR / "packaged_app_memory.json").read_text(encoding="utf-8"))
    v22 = json.loads((BENCH_DIR / "v22_expr_and_holdout3000.json").read_text(encoding="utf-8"))
    aud1200 = json.loads((BENCH_DIR / "stress_audio_1200.json").read_text(encoding="utf-8"))
    exam = json.loads((BENCH_DIR / "text_exam_result.json").read_text(encoding="utf-8"))

    for path in (
        make_chart_1_quantization(w2),
        make_chart_2_catch_and_false_alarm(v22, aud1200, exam),
        make_chart_3_vram_and_exam(memory, exam),
    ):
        print(path)


if __name__ == "__main__":
    main()
