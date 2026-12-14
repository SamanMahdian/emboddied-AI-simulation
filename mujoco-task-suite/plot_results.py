"""results/suite.csv -> media/success_vs_noise.png and a markdown table."""
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

from suite_env import TASKS

HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "suite.csv"))
rate = d.groupby(["robot", "task", "noise_mm"]).success.mean().mul(100)
colors = {"ur7e": "#257de0", "panda": "#f47230"}
labels = {"ur7e": "UR7e + 2F-140", "panda": "Panda"}

fig, axes = plt.subplots(1, len(TASKS), figsize=(13, 3.0), dpi=150, sharey=True)
for ax, task in zip(axes, TASKS):
    for robot in ["ur7e", "panda"]:
        r = rate[robot][task]
        ax.plot(r.index, r.values, "-o", color=colors[robot], lw=2, ms=5, label=labels[robot])
    ax.set_title(task, fontsize=10)
    ax.set_xticks(sorted(d.noise_mm.unique()))
    ax.set_ylim(-3, 105)
    ax.grid(True, color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_xlabel("position error [mm]", fontsize=8)
axes[0].set_ylabel("success [%]")
axes[0].legend(frameon=False, fontsize=8, loc="lower left")
fig.tight_layout()
out = os.path.join(HERE, "media", "success_vs_noise.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out)
print(f"saved {out}\n")

noises = sorted(d.noise_mm.unique())
print("| robot | task | " + " | ".join(f"{n:.0f} mm" for n in noises) + " |")
print("|---|---|" + "---|" * len(noises))
for robot in ["ur7e", "panda"]:
    for task in TASKS:
        print(f"| {robot} | {task} | " + " | ".join(f"{rate[robot][task][n]:.0f}" for n in noises) + " |")
