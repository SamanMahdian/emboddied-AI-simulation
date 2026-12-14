"""Success rate vs. number of demos, for plain BC and BC with action chunks.

    python run_experiment.py --demos ../mujoco-demo-recording/data/scripted_200.npz
"""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from bc import evaluate, load_demos, train

parser = argparse.ArgumentParser()
parser.add_argument("--demos", default="../mujoco-demo-recording/data/scripted_200.npz")
parser.add_argument("--sizes", default="10,25,50,100,200")
parser.add_argument("--seeds", type=int, default=3)
parser.add_argument("--episodes", type=int, default=50)
args = parser.parse_args()

all_demos = load_demos(args.demos)
sizes = [int(s) for s in args.sizes.split(",")]
variants = {"mlp": 1, "chunk (K=10)": 10}
results = {name: {n: [] for n in sizes} for name in variants}

for name, chunk in variants.items():
    for n in sizes:
        for seed in range(args.seeds):
            policy = train(all_demos[:n], chunk=chunk, seed=seed)
            sr = evaluate(policy, episodes=args.episodes)
            results[name][n].append(sr)
            print(f"{name:13s} demos={n:3d} seed={seed}  success={sr * 100:.0f} %", flush=True)

os.makedirs("media", exist_ok=True)
with open("media/results.json", "w") as f:
    json.dump(results, f, indent=1)

plt.figure(figsize=(5, 3.2))
for name in variants:
    mean = [np.mean(results[name][n]) * 100 for n in sizes]
    lo = [np.min(results[name][n]) * 100 for n in sizes]
    hi = [np.max(results[name][n]) * 100 for n in sizes]
    plt.errorbar(sizes, mean, yerr=[np.subtract(mean, lo), np.subtract(hi, mean)], marker="o", capsize=3, label=name)
plt.xscale("log")
plt.xticks(sizes, [str(s) for s in sizes])
plt.xlabel("number of demos")
plt.ylabel(f"lift success [%] ({args.episodes} eps)")
plt.ylim(-5, 105)
plt.grid(alpha=0.3)
plt.legend()
plt.title(f"mean, min-max over {args.seeds} training seeds", fontsize=9)
plt.tight_layout()
plt.savefig("media/success_vs_demos.png", dpi=120)
print("saved media/success_vs_demos.png")
