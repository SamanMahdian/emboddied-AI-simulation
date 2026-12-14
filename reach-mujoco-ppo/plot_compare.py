"""Both robots' training curves in one figure -> media/training_compare.png

    python plot_compare.py runs/ur7e_ppo_seed0 runs/panda_ppo_seed0
"""
import glob
import os
import sys

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

COLORS = {"ur7e": "#257de0", "panda": "#f47230"}
LABELS = {"ur7e": "UR7e (6 joints)", "panda": "Panda (7 joints)"}

fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), dpi=150)
for run in sys.argv[1:]:
    robot = os.path.basename(os.path.normpath(run)).split("_ppo")[0]
    ea = EventAccumulator(sorted(glob.glob(os.path.join(run, "**", "events.out.tfevents.*"), recursive=True))[-1])
    ea.Reload()
    for ax, tag in zip(axes, ["rollout/ep_rew_mean", "rollout/success_rate"]):
        ev = ea.Scalars(tag)
        ax.plot([e.step / 1e6 for e in ev], [e.value * (100 if "success" in tag else 1) for e in ev],
                color=COLORS[robot], lw=2, label=LABELS[robot])
for ax, title in zip(axes, ["episode reward", "success rate [%] (< 2 cm at episode end)"]):
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("env steps [M]")
    ax.grid(True, color="#e6e6e6", lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
axes[1].legend(frameon=False, loc="lower right")
fig.tight_layout()
os.makedirs("media", exist_ok=True)
fig.savefig("media/training_compare.png")
print("saved media/training_compare.png")
