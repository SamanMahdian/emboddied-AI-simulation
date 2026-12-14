"""Evaluate a trained policy and save a GIF.

    python evaluate.py runs/ur7e_ppo_seed0/policy.zip --robot ur7e
"""
import argparse
import os

import imageio
import numpy as np
from stable_baselines3 import PPO

from reach_env import ROBOTS, ReachEnv

parser = argparse.ArgumentParser()
parser.add_argument("policy")
parser.add_argument("--episodes", type=int, default=100)
parser.add_argument("--robot", default="ur7e", choices=list(ROBOTS))
parser.add_argument("--gif", default=None, help='default media/reach_<robot>.gif, "" = no GIF')
args = parser.parse_args()
if args.gif is None:
    args.gif = f"media/reach_{args.robot}.gif"

model = PPO.load(args.policy, device="cpu")
env = ReachEnv(args.robot)

final_dist, success, tilt, time_to_reach = [], [], [], []
frames = []
for ep in range(args.episodes):
    obs, _ = env.reset(seed=1000 + ep)  # different seeds than training
    reached_at = None
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        if info["is_success"] and reached_at is None:
            reached_at = env.steps
        if args.gif and ep < 3 and env.steps % 4 == 0:
            frames.append(env.render())
    final_dist.append(info["distance"])
    success.append(info["is_success"])
    tilt.append(info["tilt_deg"])
    if reached_at is not None:
        time_to_reach.append(reached_at * 0.05)

final_dist = np.array(final_dist) * 1000
print(f"episodes: {args.episodes}")
print(f"success (< 2 cm at the end): {np.mean(success) * 100:.0f} %")
print(f"final distance: median {np.median(final_dist):.1f} mm, 90th pct {np.percentile(final_dist, 90):.1f} mm")
print(f"tool tilt at the end: mean {np.mean(tilt):.1f} deg")
if time_to_reach:
    print(f"time to first reach: median {np.median(time_to_reach):.2f} s")

if args.gif:
    os.makedirs(os.path.dirname(args.gif), exist_ok=True)
    imageio.mimsave(args.gif, frames, fps=10, loop=0)
    print(f"saved {args.gif}")
