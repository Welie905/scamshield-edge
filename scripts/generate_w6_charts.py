"""W6 Chart Generator: Produce 3 high-DPI (300 DPI) Traditional Chinese charts for Word Spec & Bonus PDF."""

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

# Clean Traditional Chinese font on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BG = "#ffffff"
TEXT = "#111827"
MUTED = "#4b5563"
BLUE = "#0284c7"
TEAL = "#059669"
AMBER = "#d97706"
CRIMSON = "#dc2626"
SLATE = "#64748b"


def make_chart_1_quantization(w2: dict) -> Path:
    rows = [r for r in w2["results"] if r["model_dir"] == "community_forensics" and not r.get("error")]
    labels = [
        "FP32\n(CPU)",
        "FP32\n(RTX 3050)",
        "FP16 量化\n(RTX 3050)",
        "INT8 量化\n(RTX 3050)",
    ]
    sizes = [r["size_mb"] for r in rows]
    latencies = [r["avg_latency_ms"] for r in rows]
    vrams = [r["vram_delta_mb"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), dpi=300)
    fig.patch.set_facecolor(BG)

    colors = [SLATE, BLUE, TEAL, AMBER]

    # Panel 1: Model Size
    bars = axes[0].bar(labels, sizes, color=colors, width=0.58)
    axes[0].set_title("模型檔案體積 (MB) ↓ 越小越好", fontsize=11, fontweight="bold", color=TEXT, pad=10)
    axes[0].set_ylabel("MB", color=MUTED)
    axes[0].set_ylim(0, max(sizes) * 1.22)
    for b, val in zip(bars, sizes):
        axes[0].text(b.get_x() + b.get_width() / 2, val + 3, f"{val:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel 2: Latency
    bars = axes[1].bar(labels, latencies, color=colors, width=0.58)
    axes[1].set_title("單張推論延遲 (ms) ↓ 越低越快", fontsize=11, fontweight="bold", color=TEXT, pad=10)
    axes[1].set_ylabel("ms", color=MUTED)
    axes[1].set_ylim(0, max(latencies) * 1.22)
    for b, val in zip(bars, latencies):
        axes[1].text(b.get_x() + b.get_width() / 2, val + 5, f"{val:.1f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Panel 3: VRAM Delta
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

    fig.suptitle("ScamShield Edge — RTX 3050 4GB 離線輕量化實測對比（CommunityForensics ViT-Small）", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = OUT_DIR / "chart_1_quantization_tradeoff.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_chart_2_confusion_and_metrics(w6: dict) -> Path:
    fp16 = w6["deepfake_v2_fp16"]
    int8 = w6["deepfake_v2_int8"]
    e2e = w6["e2e_pipeline_fp16"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=300)
    fig.patch.set_facecolor(BG)

    # Left: Confusion Matrix of E2E Pipeline (100 samples)
    cm = np.array([[e2e["tn"], e2e["fp"]], [e2e["fn"], e2e["tp"]]])
    im = axes[0].imshow(cm, cmap="Blues", vmin=0, vmax=50)
    axes[0].set_xticks([0, 1])
    axes[0].set_yticks([0, 1])
    axes[0].set_xticklabels(["預測：真實 (REAL)", "預測：偽造 (FAKE)"], fontsize=9.5)
    axes[0].set_yticklabels(["實際：真實 (REAL)", "實際：偽造 (FAKE)"], fontsize=9.5)
    axes[0].set_title(f"100 張公開資料集端對端混淆矩陣\n(Accuracy {e2e['accuracy_pct']}% | F1 {e2e['f1_pct']}%)", fontsize=11, fontweight="bold", pad=10)
    labels_cm = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            v = cm[i, j]
            color = "white" if v >= 28 else TEXT
            axes[0].text(j, i, f"{labels_cm[i][j]}\n{v}", ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    # Right: FP16 vs INT8 vs E2E Metrics Bar Comparison
    metric_names = ["準確率\n(Accuracy)", "精確率\n(Precision)", "召回率\n(Recall)", "F1 分數\n(F1-Score)"]
    x = np.arange(len(metric_names))
    w = 0.25
    v_fp16 = [fp16["accuracy_pct"], fp16["precision_pct"], fp16["recall_pct"], fp16["f1_pct"]]
    v_int8 = [int8["accuracy_pct"], int8["precision_pct"], int8["recall_pct"], int8["f1_pct"]]
    v_e2e = [e2e["accuracy_pct"], e2e["precision_pct"], e2e["recall_pct"], e2e["f1_pct"]]

    b1 = axes[1].bar(x - w, v_fp16, width=w, label=f"FP16 ({fp16['size_mb']} MB)", color=BLUE)
    b2 = axes[1].bar(x, v_int8, width=w, label=f"INT8 ({int8['size_mb']} MB)", color=AMBER)
    b3 = axes[1].bar(x + w, v_e2e, width=w, label=f"E2E 雙模型 ({e2e['avg_latency_ms']} ms)", color=TEAL)

    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metric_names, fontsize=9)
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("百分比 (%)", color=MUTED)
    axes[1].set_title("FP16 / INT8 量化無損驗證與端對端指標", fontsize=11, fontweight="bold", pad=10)
    axes[1].legend(loc="lower right", fontsize=8.5, framealpha=0.95)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out = OUT_DIR / "chart_2_confusion_and_metrics.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_chart_3_vram_and_agent(w4: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), dpi=300)
    fig.patch.set_facecolor(BG)

    # Left: RTX 3050 4GB VRAM Budget Breakdown
    used = w4["hardware"]["vram_used_mb"]
    total = w4["hardware"]["vram_total_mb"]
    free = max(0.0, total - used)
    sizes = [used, free]
    pie_labels = [f"ScamShield 全系統常駐\n{used:.0f} MB ({used/total*100:.1f}%)", f"剩餘可用顯存\n{free:.0f} MB ({free/total*100:.1f}%)"]
    axes[0].pie(
        sizes,
        labels=pie_labels,
        colors=[BLUE, "#e2e8f0"],
        startangle=140,
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 9.5, "fontweight": "bold"},
    )
    axes[0].text(0, 0, f"RTX 3050\n4 GB VRAM\n\n目標上限\n< 2,500 MB", ha="center", va="center", fontsize=9.5, fontweight="bold", color=TEXT)
    axes[0].set_title("三模態＋Agent 全載入顯存佔用極致輕量化", fontsize=11, fontweight="bold", pad=10)

    # Right: W4 Agentic AI 5 Scenarios Risk Scores
    scenarios = w4["scenarios"]
    s_labels = [
        "S1 假檢警視訊\n(假臉+語音+話術)",
        "S2 假投資截圖\n(OCR+仿冒網址)",
        "S3 假監理站\n釣魚簡訊",
        "S4 真實人臉\n+家人對話",
        "S5 台灣官方\n.gov.tw 白名單",
    ]
    scores = [s["final_risk_score_100"] for s in scenarios]
    bar_colors = [CRIMSON if sc >= 75 else (AMBER if sc >= 40 else TEAL) for sc in scores]

    y = np.arange(len(s_labels))
    bars = axes[1].barh(y, scores, color=bar_colors, height=0.55)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(s_labels, fontsize=8.8)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 115)
    axes[1].set_xlabel("Agentic AI 綜合風險分數 (0–100)", color=MUTED)
    axes[1].set_title("Agentic AI 五大台灣實戰情境鑑識結果（5/5 全通過）", fontsize=11, fontweight="bold", pad=10)
    axes[1].axvline(50, color=SLATE, linestyle="--", linewidth=1, alpha=0.7)
    for b, sc, s_obj in zip(bars, scores, scenarios):
        axes[1].text(sc + 2.0, b.get_y() + b.get_height() / 2, f"{sc:.1f} [{s_obj['risk_level']}]", va="center", fontsize=8.5, fontweight="bold")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out = OUT_DIR / "chart_3_vram_and_agent.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    w2 = json.loads((BENCH_DIR / "w2_vision_benchmark.json").read_text(encoding="utf-8"))
    w4 = json.loads((BENCH_DIR / "w4_agent_benchmark.json").read_text(encoding="utf-8"))
    w6 = json.loads((BENCH_DIR / "w6_full_eval_100.json").read_text(encoding="utf-8"))

    p1 = make_chart_1_quantization(w2)
    p2 = make_chart_2_confusion_and_metrics(w6)
    p3 = make_chart_3_vram_and_agent(w4)
    print("Generated charts:")
    for p in (p1, p2, p3):
        print(" ", p)


if __name__ == "__main__":
    main()
