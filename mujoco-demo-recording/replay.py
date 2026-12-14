"""Replays recorded demos (open loop, same start state) and saves a GIF.

    python replay.py data/scripted_200.npz --n 2
"""
import argparse
import os

import imageio
import numpy as np

from lift_task import LiftTask, load_demos

parser = argparse.ArgumentParser()
parser.add_argument("demos")
parser.add_argument("--n", type=int, default=2)
parser.add_argument("--gif", default="media/demos.gif")
args = parser.parse_args()

demos = load_demos(args.demos)
task = LiftTask(render=True)
frames = []
for i, demo in enumerate(demos[:args.n]):
    task.reset(np.random.default_rng(0))
    # put the beaker where it was in the demo (obs[10:13] = beaker position)
    task.data.qpos[task.beaker_adr:task.beaker_adr + 3] = demo["obs"][0][10:13]
    task.data.qpos[:6] = demo["obs"][0][:6]
    task.data.ctrl[:6] = demo["obs"][0][:6]
    task.z0 = demo["obs"][0][12]
    for t, action in enumerate(demo["act"]):
        task.step(action)
        if t % 3 == 0:
            frames.append(task.render())
    print(f"demo {i}: lifted={task.lifted()}")

os.makedirs(os.path.dirname(args.gif) or ".", exist_ok=True)
imageio.mimsave(args.gif, frames, fps=7, loop=0)
print(f"saved {args.gif}")
