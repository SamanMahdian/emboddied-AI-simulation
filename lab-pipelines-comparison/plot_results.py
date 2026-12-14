"""results/results.csv -> media/success_by_condition.png and a markdown table."""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
csv = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "results.csv")
d = pd.read_csv(csv)
conditions = ["nominal", "distractors", "new_color", "new_size"]
pipelines = list(dict.fromkeys(d.pipeline))
colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]

rate = d.groupby(["pipeline", "condition"]).success.mean() * 100
n = d.groupby(["pipeline", "condition"]).size()
err = d[d.success == 1].groupby(["pipeline", "condition"]).place_err_mm.median()

fig, ax = plt.subplots(figsize=(7.5, 3.8), dpi=150)
w = 0.8 / len(pipelines)
x = np.arange(len(conditions))
for i, p in enumerate(pipelines):
    vals = [rate.get((p, c), np.nan) for c in conditions]
    bars = ax.bar(x + (i - (len(pipelines) - 1) / 2) * w, vals, w - 0.03, color=colors[i], label=p)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color="#191919")
ax.set_xticks(x, conditions)
ax.set_ylabel("success [%]")
ax.set_ylim(0, 112)
ax.yaxis.grid(True, color="#e6e6e6", linewidth=0.8)
ax.set_axisbelow(True)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, ncol=len(pipelines), loc="upper center", bbox_to_anchor=(0.5, 1.12))
fig.tight_layout()
out = os.path.join(HERE, "media", "success_by_condition.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out)
print(f"saved {out}\n")

print("| condition | " + " | ".join(pipelines) + " |")
print("|---|" + "---|" * len(pipelines))
for c in conditions:
    cells = [f"{int(rate[(p, c)] * n[(p, c)] / 100)}/{n[(p, c)]} ({err.get((p, c), float('nan')):.1f} mm)" for p in pipelines]
    print(f"| {c} | " + " | ".join(cells) + " |")
print("\nfailures:")
print(d[d.success == 0].groupby(["pipeline", "condition", "failure"]).size().to_string())
