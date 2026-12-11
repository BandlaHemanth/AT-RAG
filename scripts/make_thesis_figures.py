"""Thesis figures from the frozen results recorded in docs/tae_r_protocol_v1.md.

Every number below is copied from the protocol section named next to it; nothing is recomputed or tuned here.
Usage: python scripts/make_thesis_figures.py thesis/figures
"""
import sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10,
    "legend.frameon": False, "figure.dpi": 150,
})
ORANGE, BLUE, GREY, LIGHT, DARK = "#D55E00", "#0072B2", "#8C8C8C", "#C9C9C9", "#333333"
DATASETS = ["2WikiMultiHopQA", "HotpotQA", "MuSiQue"]


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def gold_availability(out):
    # Sections 21 (2Wiki) and 23 (replication analysis): share of questions with all gold paragraphs searchable.
    # Only the original filter and TAE-R are compared; unfiltered search and the oracle keep every gold
    # paragraph by definition and are shown as a 100% reference line.
    methods = ["Original AT-RAG (single topic)", "TAE-R"]
    vals = {"2WikiMultiHopQA": [31.50, 96.44], "HotpotQA": [36.22, 94.67], "MuSiQue": [30.21, 92.85]}
    colors = [ORANGE, BLUE]
    fig, ax = plt.subplots(figsize=(6.0, 2.9))
    x = np.arange(len(DATASETS))
    w = 0.32
    ax.axhline(100, color=GREY, linestyle="--", linewidth=0.9, zorder=0,
               label="Unfiltered search and oracle (100%)")
    for i, (m, c) in enumerate(zip(methods, colors)):
        v = [vals[d][i] for d in DATASETS]
        bars = ax.bar(x + (i - 0.5) * w, v, w, label=m, color=c)
        for b, val in zip(bars, v):
            label = f"{int(val * 10 + 0.5) / 10:.1f}"  # round half up, as in the text (92.85 -> 92.9)
            ax.text(b.get_x() + b.get_width() / 2, val - 7, label, ha="center", fontsize=8, color="white",
                    fontweight="bold")
    ax.set_xticks(x, DATASETS)
    ax.set_ylabel("Gold availability (%)")
    ax.set_ylim(0, 118)
    ax.legend(ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    save(fig, out, "gold_availability")


def final_allgold(out):
    # Sections 18 (2Wiki, H2) and 23 (replication): final AllGold@5 with the MiniLM retriever.
    methods = ["Strict", "Fixed three", "TAE V1", "TAE V2", "TAE-R", "TAE-R-P1", "Unfiltered", "Oracle"]
    vals = {"2WikiMultiHopQA": [7.08, 8.07, 12.50, 14.21, 16.52, 16.38, 16.65, 20.87],
            "HotpotQA": [16.44, 18.99, 24.79, 29.76, 34.83, 34.83, 35.03, 40.22],
            "MuSiQue": [6.16, 6.22, 7.87, 8.97, 10.29, 10.02, 10.29, 12.49]}
    colors = [ORANGE, LIGHT, GREY, "#5E5E5E", BLUE, "#56B4E9", DARK, "#E5E5E5"]
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.7), sharey=False)
    for ax, d in zip(axes, DATASETS):
        v = vals[d]
        ax.bar(range(len(methods)), v, color=colors, edgecolor=["none"] * 7 + [DARK], linewidth=0.6)
        ax.set_xticks(range(len(methods)), methods, rotation=60, ha="right", fontsize=7)
        ax.set_title(d)
        ax.set_ylim(0, max(v) * 1.18)
        for i in (0, 4):
            ax.text(i, v[i] + max(v) * 0.02, f"{v[i]:.1f}", ha="center", fontsize=7)
    axes[0].set_ylabel(r"AllGold@5 (%)")
    save(fig, out, "final_allgold_minilm")


def cost_accuracy(out):
    # Section 18 (2Wiki, H2): mean searched share of the corpus vs AllGold@5.
    pts = [("Strict", 0.373, 7.08, ORANGE), ("Fixed three", 0.377, 8.07, GREY), ("TAE V1", 0.668, 12.50, GREY),
           ("TAE V2", 0.788, 14.21, GREY), ("TAE-R", 0.868, 16.52, BLUE), ("TAE-R-P1", 0.975, 16.38, "#56B4E9"),
           ("Unfiltered", 1.000, 16.65, DARK), ("Oracle", 0.453, 20.87, "#009E73")]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    offs = {"Strict": (0.02, -1.4), "Fixed three": (0.02, 0.6), "TAE-R": (-0.13, 0.6), "TAE-R-P1": (-0.03, -1.7),
            "Unfiltered": (-0.11, 0.7), "Oracle": (0.02, 0.4), "TAE V1": (0.02, -1.2), "TAE V2": (0.02, -1.3)}
    for name, x, y, c in pts:
        ax.scatter(x, y, s=40, color=c, zorder=3, marker="D" if name == "Oracle" else "o")
        dx, dy = offs[name]
        ax.annotate(name, (x + dx, y + dy), fontsize=7.5)
    ax.set_xlabel("Mean share of the corpus searched")
    ax.set_ylabel("AllGold@5 (%)")
    ax.set_xlim(0.3, 1.08)
    ax.set_ylim(4, 23)
    save(fig, out, "cost_accuracy_2wiki")


def by_type(out):
    # Section 21 (2Wiki, H2): AllGold@5 by question type.
    types = ["Comparison\n(2,891)", "Compositional\n(4,999)", "Inference\n(1,458)", "Bridge comp.\n(2,628)"]
    methods = ["Strict", "TAE-R", "Unfiltered", "Oracle"]
    v = np.array([[14.87, 44.79, 45.07, 54.79], [5.86, 9.82, 9.90, 13.26], [8.57, 13.24, 13.44, 17.28],
                  [0.0, 0.0, 0.0, 0.0]])
    colors = [ORANGE, BLUE, DARK, "#009E73"]
    fig, ax = plt.subplots(figsize=(6.0, 2.7))
    x = np.arange(len(types))
    w = 0.2
    for j, (m, c) in enumerate(zip(methods, colors)):
        ax.bar(x + (j - 1.5) * w, v[:, j], w, label=m, color=c)
    ax.set_xticks(x, types, fontsize=8)
    ax.text(3, 2, "0 for every method", ha="center", fontsize=7.5)
    ax.set_ylabel("AllGold@5 (%)")
    ax.legend(ncol=4, fontsize=8, loc="upper right")
    ax.set_ylim(0, 62)
    save(fig, out, "by_type_2wiki")


def backbone_bars(out):
    # Section 25 (backbone results): AllGold@5 of strict and TAE-R, MiniLM vs E5 + BGE reranker.
    minilm = {"strict": [7.08, 16.44, 6.16], "taer": [16.52, 34.83, 10.29]}
    strong = {"strict": [13.86, 28.95, 9.52], "taer": [37.05, 71.39, 18.44]}
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    x = np.arange(3)
    w = 0.19
    series = [("Original, MiniLM", minilm["strict"], "#F2B391"), ("Original, strong backbone", strong["strict"], ORANGE),
              ("TAE-R, MiniLM", minilm["taer"], "#8CC0E0"), ("TAE-R, strong backbone", strong["taer"], BLUE)]
    for i, (label, vals, c) in enumerate(series):
        bars = ax.bar(x + (i - 1.5) * w, vals, w, label=label, color=c)
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, val + 1.0, f"{val:.1f}", ha="center", fontsize=6.5)
    ax.set_xticks(x, DATASETS)
    ax.set_ylabel("AllGold@5 (%)")
    ax.set_ylim(0, 96)
    ax.legend(ncol=2, fontsize=7.5, loc="upper left")
    save(fig, out, "backbone_bars")


def em_bars(out):
    # Sections 20, 23 (MiniLM end-to-end) and 25 (strong-backbone end-to-end): exact match.
    data = {"MiniLM": {"Original": [17.4, 29.3, 7.3], "No filter": [28.8, 35.7, 9.3], "TAE-R": [29.6, 35.0, 8.3]},
            "E5 + BGE reranker": {"Original": [23.2, 31.7, 8.3], "No filter": [40.6, 44.0, 13.3],
                                  "TAE-R": [40.8, 44.0, 14.0]}}
    colors = {"Original": ORANGE, "No filter": DARK, "TAE-R": BLUE}
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.7), sharey=True)
    x = np.arange(3)
    w = 0.26
    for ax, (bb, d) in zip(axes, data.items()):
        for i, (sysname, vals) in enumerate(d.items()):
            bars = ax.bar(x + (i - 1) * w, vals, w, label=sysname, color=colors[sysname])
            for b, val in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, val + 0.8, f"{val:.1f}", ha="center", fontsize=6.5)
        ax.set_xticks(x, ["2Wiki\n(500)", "HotpotQA\n(300)", "MuSiQue\n(300)"], fontsize=8)
        ax.set_title(f"Retriever: {bb}")
    axes[0].set_ylabel("Exact match (%)")
    axes[0].set_ylim(0, 50)
    axes[0].legend(fontsize=7.5, loc="upper right")
    save(fig, out, "em_bars")


def other_filters(out):
    # Section 26 (amendment v5.0, H2): final AllGold@5 of the filtering rules of other work, same setting.
    series = [("Original AT-RAG", [7.08, 16.44, 6.16], ORANGE, "none"),
              ("MODE, nearest topic", [2.10, 7.63, 3.08], "#D9D9D9", "none"),
              ("MODE, two nearest", [2.96, 9.54, 3.85], "#A6A6A6", "none"),
              ("Selective search, top 1", [8.29, 18.55, 7.10], "#E3B5CF", "none"),
              ("Selective search, top 3", [15.35, 33.33, 9.85], "#B5528A", "none"),
              ("TAE-R", [16.52, 34.83, 10.29], BLUE, "none"),
              ("Unfiltered search", [16.65, 35.03, 10.29], "white", DARK)]
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    x = np.arange(3)
    w = 0.118
    for i, (label, vals, c, edge) in enumerate(series):
        bars = ax.bar(x + (i - 3) * w, vals, w, label=label, color=c, edgecolor=edge, linewidth=0.7)
        for b, val in zip(bars, vals):
            label = str(Decimal(str(val)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))  # 15.35 -> 15.4
            ax.text(b.get_x() + b.get_width() / 2, val + 0.6, label, ha="center", fontsize=5.6)
    ax.set_xticks(x, DATASETS)
    ax.set_ylabel("AllGold@5 (%)")
    ax.set_ylim(0, 46)
    ax.legend(ncol=3, fontsize=7, loc="upper left")
    save(fig, out, "other_filters")

def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in (gold_availability, final_allgold, cost_accuracy, by_type, backbone_bars, em_bars, other_filters):
        f(out)
        print("wrote", f.__name__)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "thesis/figures")
