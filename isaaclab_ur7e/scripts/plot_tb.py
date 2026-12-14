"""Plot curves from an rsl_rl run (tensorboard logs).

    python scripts/plot_tb.py logs/rsl_rl/ur7e_beaker_lift/<run> --out ../ur7e-beaker-lift-isaaclab/media/training.png

With no --tags it plots the mean reward and episode length. To see what
tags a run has: --list
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

parser = argparse.ArgumentParser()
parser.add_argument("run_dir")
parser.add_argument("--tags", nargs="*", default=["Train/mean_reward", "Train/mean_episode_length"])
parser.add_argument("--out", default="training.png")
parser.add_argument("--list", action="store_true")
args = parser.parse_args()

event_file = sorted(glob.glob(os.path.join(args.run_dir, "events.out.tfevents.*")))[-1]
ea = EventAccumulator(event_file, size_guidance={"scalars": 0})
ea.Reload()
if args.list:
    print("\n".join(ea.Tags()["scalars"]))
    raise SystemExit

fig, axes = plt.subplots(1, len(args.tags), figsize=(4 * len(args.tags), 3), squeeze=False)
for ax, tag in zip(axes[0], args.tags):
    events = ea.Scalars(tag)
    ax.plot([e.step for e in events], [e.value for e in events])
    ax.set_title(tag, fontsize=9)
    ax.set_xlabel("iteration")
    ax.grid(alpha=0.3)
plt.tight_layout()
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
plt.savefig(args.out, dpi=120)
print(f"saved {args.out}")
