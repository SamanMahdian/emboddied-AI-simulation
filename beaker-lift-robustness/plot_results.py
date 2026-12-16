"""Bar chart of results.csv from run_tests.bat.

    python beaker-lift-robustness/plot_results.py beaker-lift-robustness/results.csv
"""
import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

rows = list(csv.DictReader(open(sys.argv[1])))
conditions = list(dict.fromkeys(r["label"] for r in rows))
checkpoints = list(dict.fromkeys(r["checkpoint"] for r in rows))
names = ["no DR", "DR"] if len(checkpoints) == 2 else checkpoints

x = np.arange(len(conditions))
w = 0.8 / len(checkpoints)
plt.figure(figsize=(6, 3.2))
for i, (ckpt, name) in enumerate(zip(checkpoints, names)):
    vals = [next((float(r["success_pct"]) for r in rows if r["label"] == c and r["checkpoint"] == ckpt), np.nan)
            for c in conditions]
    bars = plt.bar(x + i * w - 0.4 + w / 2, vals, w, label=name)
    plt.bar_label(bars, fmt="%.1f", fontsize=8)
plt.xticks(x, conditions)
plt.ylabel("success [%]")
plt.ylim(0, 110)
plt.grid(axis="y", alpha=0.3)
plt.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
plt.tight_layout()
out = os.path.join(os.path.dirname(sys.argv[1]), "media", "robustness.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
plt.savefig(out, dpi=120)
print(f"saved {out}")
