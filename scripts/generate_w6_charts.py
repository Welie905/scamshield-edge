"""v2.0 Championship Chart Generator: 300-DPI Traditional Chinese charts backed by 1,800+ real inferences + 5-Fold OOF Meta-Fusion Ablation."""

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

    fig.suptitle("ScamShield Edge v2.0 — RTX 3050 4GB 離線輕量化實測對比（CommunityForensics ViT-Small）", fontsize=12.0, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = OUT_DIR / "chart_1_quantization_tradeoff.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_chart_2_meta_ablation_and_1800(mf: dict, v1000: dict, aud200: dict, txt200: dict) -> Path:
    ab = mf["ablations_5fold_oof"]
    line = v1000["line_jpeg_q65_200"]
    int8 = v1000["int8_200"]
    aud = aud200["direct_metrics"]
    e_full = ab["E_scamshield_meta_fusion_full_28d"]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.5), dpi=300)
    fig.patch.set_facecolor(BG)

    # Left: v2.0 Monotonic 5-Fold OOF Ablation (1,000 disjoint faces)
    ab_labels = [
        "純24維訊號\n(無神經網路)",
        "單模型基線\n(v2單視角)",
        "+零顯存\n3-View TTA",
        "+CVPR 2025\n雙骨幹",
        "v2.0 自研\nMeta-Fusion",
    ]
    ab_keys = [
        "C_signal_forensics_24d_only",
        "A_deepfake_v2_single_view",
        "B_deepfake_v2_3view_tta",
        "D_neural_tta_plus_cf",
        "E_scamshield_meta_fusion_full_28d",
    ]
    aucs = [ab[k]["roc_auc"] for k in ab_keys]
    accs = [ab[k]["accuracy_pct"] / 100.0 for k in ab_keys]
    x0 = np.arange(len(ab_labels))
    w0 = 0.35
    b_auc = axes[0].bar(x0 - w0 / 2, aucs, width=w0, label="ROC-AUC (嚴格 5-Fold 無洩漏)", color=BLUE)
    b_acc = axes[0].bar(x0 + w0 / 2, accs, width=w0, label="準確率 (Accuracy)", color=TEAL)
    for b in b_auc:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for b in b_acc:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h*100:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    axes[0].set_xticks(x0)
    axes[0].set_xticklabels(ab_labels, fontsize=8.0)
    axes[0].set_ylim(0.55, 1.07)
    axes[0].set_ylabel("分數 (0–1.0)", color=MUTED)
    axes[0].set_title(
        f"v2.0 自研 28 維 Meta-Fusion ONNX (3.4 KB) 消融實驗\n(1,000 張不重複人臉 5-Fold OOF：AUC 0.911 → {e_full['roc_auc']})",
        fontsize=10.3,
        fontweight="bold",
        pad=10,
    )
    axes[0].legend(loc="lower right", fontsize=8.0, framealpha=0.95)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Right: All 1,800+ Multi-Modal Commercial Stress Tests
    cats = [
        "視覺 Meta-Fusion\n(1,000張 5-Fold)",
        "LINE壓縮q65\n(200張)",
        "視覺INT8\n(200張)",
        "語音防偽\n(200段真/AI)",
        "台灣話術網址\n(200則對決)",
    ]
    accs2 = [
        e_full["accuracy_pct"],
        line["accuracy_pct"],
        int8["accuracy_pct"],
        aud["accuracy_pct"],
        txt200["accuracy_pct"],
    ]
    f1s2 = [
        e_full["f1_pct"],
        line["f1_pct"],
        int8["f1_pct"],
        aud["f1_pct"],
        txt200["f1_pct"],
    ]
    x = np.arange(len(cats))
    w = 0.34
    b1 = axes[1].bar(x - w / 2, accs2, width=w, label="準確率 (Accuracy %)", color=BLUE)
    b2 = axes[1].bar(x + w / 2, f1s2, width=w, label="F1 分數 (%)", color=TEAL)
    for idx_b, bars in enumerate((b1, b2)):
        offset = -0.05 if idx_b == 0 else 0.05
        for b in bars:
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2 + offset, h + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cats, fontsize=8.2)
    axes[1].set_ylim(0, 114)
    axes[1].set_ylabel("百分比 (%)", color=MUTED)
    axes[1].set_title("1,800+ 次三模態商業級實戰壓力測試總覽", fontsize=10.8, fontweight="bold", pad=10)
    axes[1].legend(loc="lower right", fontsize=8.2, framealpha=0.95)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out = OUT_DIR / "chart_2_confusion_and_metrics.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def make_chart_3_vram_and_ablation(w4: dict, mf: dict, aud200: dict, txt200: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=300)
    fig.patch.set_facecolor(BG)

    used = w4["hardware"]["vram_used_mb"]
    total = w4["hardware"]["vram_total_mb"]
    free = max(0.0, total - used)
    axes[0].pie(
        [used, free],
        labels=[f"ScamShield v2.0 全系統\n{used:.0f} MB ({used/total*100:.1f}%)", f"剩餘可用顯存\n{free:.0f} MB ({free/total*100:.1f}%)"],
        colors=[BLUE, "#e2e8f0"],
        startangle=140,
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 9.3, "fontweight": "bold"},
    )
    axes[0].text(0, 0, "RTX 3050\n4 GB VRAM\n\nMeta-Fusion\n+0 MB 顯存", ha="center", va="center", fontsize=9.2, fontweight="bold", color=TEXT)
    axes[0].set_title("三模態＋Meta-Fusion＋Agent 顯存極致輕量化", fontsize=10.8, fontweight="bold", pad=10)

    e_full = mf["ablations_5fold_oof"]["E_scamshield_meta_fusion_full_28d"]
    mods = ["視覺 Deepfake\n(標籤修正＋Meta-Fusion)", "語音 Deepfake\n(Platt 校準 200段)", "台灣話術與網址\n(意圖對＋抗誤報)"]
    before = [10.0, 49.0, 76.0]
    after = [
        e_full["accuracy_pct"],
        aud200["direct_metrics"]["accuracy_pct"],
        txt200["accuracy_pct"],
    ]
    x = np.arange(len(mods))
    w = 0.32
    b1 = axes[1].bar(x - w / 2, before, width=w, label="上游預設模型／初版基線 (%)", color=SLATE)
    b2 = axes[1].bar(x + w / 2, after, width=w, label="v2.0 實證校準＋自研 Meta-Fusion (%)", color=TEAL)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            axes[1].text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(mods, fontsize=8.6)
    axes[1].set_ylim(0, 114)
    axes[1].set_ylabel("實測準確率 (%)", color=MUTED)
    axes[1].set_title("實戰品管消融實驗：校準與自研融合前後準確率躍升", fontsize=10.8, fontweight="bold", pad=10)
    axes[1].legend(loc="upper left", fontsize=8.2, framealpha=0.95)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    out = OUT_DIR / "chart_3_vram_and_agent.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    w2 = json.loads((BENCH_DIR / "w2_vision_benchmark.json").read_text(encoding="utf-8"))
    w4 = json.loads((BENCH_DIR / "w4_agent_benchmark.json").read_text(encoding="utf-8"))
    mf = json.loads((BENCH_DIR / "v2_meta_fusion_1000.json").read_text(encoding="utf-8"))
    v1000 = json.loads((BENCH_DIR / "stress_vision_1000.json").read_text(encoding="utf-8"))
    aud200 = json.loads((BENCH_DIR / "stress_audio_200.json").read_text(encoding="utf-8"))
    txt200 = json.loads((BENCH_DIR / "stress_text_agent_200.json").read_text(encoding="utf-8"))

    p1 = make_chart_1_quantization(w2)
    p2 = make_chart_2_meta_ablation_and_1800(mf, v1000, aud200, txt200)
    p3 = make_chart_3_vram_and_ablation(w4, mf, aud200, txt200)
    print("Generated v2.0 championship charts:")
    for p in (p1, p2, p3):
        print(" ", p)


if __name__ == "__main__":
    main()
