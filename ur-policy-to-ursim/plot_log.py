"""Distance to goal over time from one or more run logs.

    python plot_log.py run_log.csv ursim_log.csv --labels "MuJoCo" "URSim"
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("logs", nargs="+")
parser.add_argument("--labels", nargs="*")
parser.add_argument("--out", default="media/distance.png")
args = parser.parse_args()

plt.figure(figsize=(5, 3))
for i, path in enumerate(args.logs):
    log = np.loadtxt(path, delimiter=",", skiprows=1)
    label = args.labels[i] if args.labels else os.path.basename(path)
    plt.plot(log[:, 0], log[:, -1] * 1000, label=label)
plt.yscale("log")
plt.xlabel("time [s]")
plt.ylabel("TCP distance to goal [mm]")
plt.grid(alpha=0.3, which="both")
plt.legend()
plt.tight_layout()
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
plt.savefig(args.out, dpi=120)
print(f"saved {args.out}")
