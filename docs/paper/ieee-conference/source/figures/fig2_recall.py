"""Figure 2: mean recall@6 by question category for BM25, dense and RRF fusion.

Reads analysis/retrieval_stats.json (computed from the archived rankings).
Static print figure at IEEE single-column width; hatching carries identity in grayscale.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

root = Path(sys.argv[1])
stats = json.loads((root / "analysis/retrieval_stats.json").read_text())
font_manager.fontManager.addfont("/System/Library/Fonts/Supplemental/Times New Roman.ttf")
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8, "hatch.linewidth": 0.6,
                     "axes.linewidth": 0.6})

order = [("factual", "Factual"), ("causal", "Causal"), ("cross_commit", "Linked change"),
         ("evolution", "Evolution")]
series = [("bm25", "BM25", "#257de0", ""), ("dense", "Dense", "#f47230", "////"),
          ("fused", "RRF fusion", "#00b894", "\\\\\\\\")]

fig, ax = plt.subplots(figsize=(243 / 72, 1.9))
bw, gap = 0.25, 0.02
for si, (key, label, color, hatch) in enumerate(series):
    xs, ys = [], []
    for gi, (cat, _) in enumerate(order):
        xs.append(gi + (si - 1) * (bw + gap))
        ys.append(stats["by_type"][cat][key]["recall"])
    ax.bar(xs, ys, width=bw, color=color, edgecolor="#1f1f1f", linewidth=0.5, hatch=hatch, label=label,
           zorder=2)
# Label ceiling: the best recall@6 any ranking could reach given the label count
for gi, (cat, _) in enumerate(order):
    c = stats["by_type"][cat]["ceiling"]
    ax.plot([gi - 0.42, gi + 0.42], [c, c], color="#1f1f1f", linewidth=0.8, linestyle=(0, (2, 1.2)),
            zorder=3, label="Label ceiling" if gi == 0 else None)
    n = stats["by_type"][cat]["n"]
    ax.text(gi, -0.155, f"n = {n}", ha="center", va="top", fontsize=7, color="#444444",
            transform=ax.get_xaxis_transform())

ax.set_xticks(range(len(order)), [name for _, name in order])
ax.set_ylim(0, 1.08)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_ylabel("Mean recall@6")
ax.yaxis.grid(True, color="#d9d9d9", linewidth=0.5, zorder=0)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.tick_params(length=2, width=0.5)
h, l = ax.get_legend_handles_labels()
order_idx = [l.index(x) for x in ["BM25", "Dense", "RRF fusion", "Label ceiling"]]
ax.legend([h[i] for i in order_idx], [l[i] for i in order_idx], ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=7,
          handlelength=1.6, columnspacing=0.9, handletextpad=0.4)
fig.subplots_adjust(left=0.13, right=0.99, top=0.86, bottom=0.20)
fig.savefig(root / "figures/fig2_recall.png", dpi=600)
print("ok")
