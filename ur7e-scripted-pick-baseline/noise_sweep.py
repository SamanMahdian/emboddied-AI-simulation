"""How much beaker position error can the scripted grasp take?

Runs scripted_pick.py for several noise levels and plots the success rate.

    python noise_sweep.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from scripted_pick import Runner

NOISE_MM = [0, 5, 10, 15, 20, 25, 30, 40]
EPISODES = 100

lift, place = [], []
for noise in NOISE_MM:
    rng = np.random.default_rng(0)
    runner = Runner(noise_mm=noise)
    results = [runner.run_episode(rng) for _ in range(EPISODES)]
    lift.append(np.mean([r["lifted"] for r in results]) * 100)
    place.append(np.mean([r["placed"] for r in results]) * 100)
    print(f"noise +-{noise:2d} mm   lift {lift[-1]:5.1f} %   place {place[-1]:5.1f} %")

os.makedirs("media", exist_ok=True)
plt.figure(figsize=(5, 3.2))
plt.plot(NOISE_MM, lift, "o-", label="lifted > 10 cm")
plt.plot(NOISE_MM, place, "s-", label="placed within 2 cm")
plt.xlabel("beaker position error [mm] (uniform, +-)")
plt.ylabel(f"success [%] ({EPISODES} episodes)")
plt.ylim(-5, 105)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("media/noise_sweep.png", dpi=120)
print("saved media/noise_sweep.png")
