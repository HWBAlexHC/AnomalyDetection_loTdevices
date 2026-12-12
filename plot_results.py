"""Chart: detection at the 1% false-alarm budget, by held-out family and model.

    python plot_results.py            # reads results/evaluation.csv

Dot = average over the 5 folds. Line = lowest to highest fold.
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, PURPLE, ORANGE, INK, GRID = "#2166ac", "#7b3294", "#d6604d", "#222222", "#e6e6e6"
NAMES = {
    "ARP_poisioning": "ARP poisoning",
    "DDOS_Slowloris": "Slowloris",
    "DOS_SYN_Hping": "SYN flood (Hping)",
    "NMAP_ALL": "All Nmap scans together",
    "NMAP_UDP_SCAN": "Nmap UDP scan alone",
}
MODELS = {
    "gradient_boosting": ("Gradient boosting (supervised)", BLUE),
    "mlp": ("MLP (supervised)", PURPLE),
    "isolation_forest": ("Isolation Forest (normal traffic only)", ORANGE),
}
ROW_GAP = 0.22  # vertical distance between the models' lines within one family


def main(csv: str = "results/evaluation.csv", out: str = "results/detection_by_family.png") -> None:
    res = pd.read_csv(csv)
    res = res[res["family"] == "ALL"]
    models = {m: v for m, v in MODELS.items() if m in set(res["model"])}  # models in csv
    agg = res.groupby(["holdout", "model"])["detection"].agg(["mean", "min", "max"]).reset_index()
    n_unseen = res.groupby("holdout")["n_unseen"].first()
    gap = agg.pivot(index="holdout", columns="model", values="mean")
    order = (gap["gradient_boosting"] - gap["isolation_forest"]).sort_values().index.tolist()

    fig, ax = plt.subplots(figsize=(9, 5.6), dpi=200)
    offsets = [ROW_GAP * ((len(models) - 1) / 2 - k) for k in range(len(models))]  # centred on each family's row
    for i, g in enumerate(order):
        for (m, (label, color)), dy in zip(models.items(), offsets):
            r = agg[(agg.holdout == g) & (agg.model == m)].iloc[0]
            y = i + dy
            ax.plot([r["min"], r["max"]], [y, y], color=color, lw=1.6, solid_capstyle="round", zorder=2)
            ax.plot([r["mean"]], [y], "o", color=color, ms=7, mec="white", mew=1.5, zorder=3)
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
    for m, (label, color) in models.items():
        ax.plot([], [], "o", color=color, label=label, ms=7)
    ax.legend(loc="upper center", bbox_to_anchor=(0.42, 1.13), ncol=len(models), frameon=False, fontsize=9,
              handletextpad=0.3, columnspacing=1.2)
    fig.suptitle("Detection of unseen attacks at a 1% false-alarm budget", x=0.02, ha="left",
                 fontsize=12, color=INK, fontweight="bold")
    ax.set_title("Dot = average over 5 folds, line = lowest to highest fold. Validation results.",
                 loc="left", fontsize=8.5, color="#555555", pad=34)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main(*sys.argv[1:])
