"""Plots success rate and episode reward from the tensorboard logs.

    python plot_training.py runs/ur7e_ppo_seed0
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

parser = argparse.ArgumentParser()
parser.add_argument("run_dir")
args = parser.parse_args()

event_file = sorted(glob.glob(os.path.join(args.run_dir, "**", "events.out.tfevents.*"), recursive=True))[-1]
ea = EventAccumulator(event_file)
ea.Reload()

fig, axes = plt.subplots(1, 2, figsize=(8, 3))
for ax, tag, label in [(axes[0], "rollout/ep_rew_mean", "episode reward"),
                       (axes[1], "rollout/success_rate", "success rate (< 2 cm)")]:
    events = ea.Scalars(tag)
    ax.plot([e.step / 1e6 for e in events], [e.value for e in events])
    ax.set_xlabel("env steps [M]")
    ax.set_title(label, fontsize=10)
    ax.grid(alpha=0.3)
plt.tight_layout()
os.makedirs("media", exist_ok=True)
out = f"media/training_{os.path.basename(os.path.normpath(args.run_dir)).split('_ppo')[0]}.png"
plt.savefig(out, dpi=120)
print(f"saved {out}")
