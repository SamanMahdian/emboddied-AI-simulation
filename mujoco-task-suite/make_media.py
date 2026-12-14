"""README media: one GIF per robot with all five tasks, and a still grid.

    MUJOCO_GL=egl python make_media.py
"""
import os

import imageio
import numpy as np

from experts import EXPERTS
from suite_env import TASKS, Env

HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(HERE, "media")
os.makedirs(MEDIA, exist_ok=True)

grid = []
for robot in ["ur7e", "panda"]:
    frames, row = [], []
    for task in TASKS:
        env = Env(robot, task)
        env.reset(np.random.default_rng(3))
        env.frames = []
        EXPERTS[task](env)
        print(robot, task, "success" if env.success() else "FAILED")
        clip = [f[::2, ::2] for f in env.frames[::2]]   # 240x180, 5 fps of sim time at 10 fps playback
        frames += clip
        row.append(env.frames[int(len(env.frames) * 0.55)])
    imageio.mimsave(os.path.join(MEDIA, f"tasks_{robot}.gif"), frames, fps=10, loop=0)
    grid.append(np.concatenate(row, axis=1))
imageio.imwrite(os.path.join(MEDIA, "overview.png"), np.concatenate(grid, axis=0)[::2, ::2])
print("saved media/tasks_ur7e.gif, media/tasks_panda.gif, media/overview.png")
