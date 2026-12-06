"""Chart: detection at the 1% false-alarm budget, by held-out family and model.

    python plot_results.py            # reads results/evaluation_standins.csv

Dot = average over the 5 folds. Line = lowest to highest fold.
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, ORANGE, INK, GRID = "#2166ac", "#d6604d", "#222222", "#e6e6e6"
NAMES = {
    "ARP_poisioning": "ARP poisoning",
    "DDOS_Slowloris": "Slowloris",
    "DOS_SYN_Hping": "SYN flood (Hping)",
    "NMAP_ALL": "All Nmap scans together",
    "NMAP_UDP_SCAN": "Nmap UDP scan alone",
}
MODELS = {
    "gradient_boosting (stand-in)": ("Gradient boosting (supervised)", BLUE),
    "isolation_forest (stand-in)": ("Isolation Forest (normal traffic only)", ORANGE),
}


def main(csv: str = "results/evaluation_standins.csv", out: str = "results/detection_by_family.png") -> None:
    res = pd.read_csv(csv)
    res = res[res["family"] == "ALL"]
    agg = res.groupby(["holdout", "model"])["detection"].agg(["mean", "min", "max"]).reset_index()
    n_unseen = res.groupby("holdout")["n_unseen"].first()
    gap = agg.pivot(index="holdout", columns="model", values="mean")
    order = (gap["gradient_boosting (stand-in)"] - gap["isolation_forest (stand-in)"]).sort_values().index.tolist()

    fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
    for i, g in enumerate(order):
        for k, (m, (label, color)) in enumerate(MODELS.items()):
            r = agg[(agg.holdout == g) & (agg.model == m)].iloc[0]
            y = i + (0.13 if k == 0 else -0.13)
            ax.plot([r["min"], r["max"]], [y, y], color=color, lw=1.6, solid_capstyle="round", zorder=2)
            ax.plot([r["mean"]], [y], "o", color=color, ms=8, mec="white", mew=1.5, zorder=3)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{NAMES[g]}  ({n_unseen[g]:,} flows)" for g in order], fontsize=9.5, color=INK)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("Share of the unseen attack flagged, with 1% of normal validation flows flagged", fontsize=9.5, color=INK)
    ax.xaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#999999")
    ax.tick_params(length=0, colors=INK)
    for m, (label, color) in MODELS.items():
        ax.plot([], [], "o", color=color, label=label, ms=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.13), ncol=2, frameon=False, fontsize=9.5)
    fig.suptitle("Neither model wins everywhere at a 1% false-alarm budget", x=0.02, ha="left",
                 fontsize=12, color=INK, fontweight="bold")
    ax.set_title("Dot = average over 5 folds, line = lowest to highest fold. Placeholder models, default settings.",
                 loc="left", fontsize=8.5, color="#555555", pad=34)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
