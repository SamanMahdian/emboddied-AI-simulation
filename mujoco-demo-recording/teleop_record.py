"""Record beaker lift demos by hand with the keyboard.

    python teleop_record.py --out data/teleop.npz

Keys (click the viewer window first):
    arrow up / down     tool +x / -x
    arrow left / right  tool +y / -y
    page up / down      tool +z / -z
    insert / delete     close / open gripper
    enter               save this demo and start a new one
    backspace           throw this demo away and start a new one
Each key press moves the tool target 1 cm. Recording runs at 20 Hz.
Demos are saved when you close the window.
"""
import argparse
import os
import time

import mujoco.viewer
import numpy as np

from lift_task import FRAME_SKIP, LiftTask, ik, save_demos

STEP = 0.01
MOVE = {265: [STEP, 0, 0], 264: [-STEP, 0, 0], 263: [0, STEP, 0],
        262: [0, -STEP, 0], 266: [0, 0, STEP], 267: [0, 0, -STEP]}
KEY_CLOSE, KEY_OPEN, KEY_SAVE, KEY_DROP = 260, 261, 257, 259

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="data/teleop.npz")
args = parser.parse_args()

rng = np.random.default_rng()
task = LiftTask()
obs = task.reset(rng)
target = task.data.site_xpos[task.tcp].copy()
gripper = 0.0
episode = {"obs": [], "act": []}
demos = []
pending = None  # "save" or "drop"


def on_key(key):
    global target, gripper, pending
    if key in MOVE:
        target = target + np.array(MOVE[key])
    elif key == KEY_CLOSE:
        gripper = 1.0
    elif key == KEY_OPEN:
        gripper = 0.0
    elif key == KEY_SAVE:
        pending = "save"
    elif key == KEY_DROP:
        pending = "drop"


with mujoco.viewer.launch_passive(task.model, task.data, key_callback=on_key) as viewer:
    while viewer.is_running():
        start = time.time()
        if pending is not None:
            if pending == "save" and episode["obs"]:
                demos.append({k: np.array(v) for k, v in episode.items()})
                print(f"saved demo {len(demos)} ({len(episode['obs'])} steps, lifted={task.lifted()})")
            else:
                print("dropped demo")
            obs = task.reset(rng)
            target = task.data.site_xpos[task.tcp].copy()
            gripper, pending = 0.0, None
            episode = {"obs": [], "act": []}

        q_target = ik.solve(task.model, task.data.ctrl[:6], target, task.down, iters=30)
        action = np.append(q_target - task.data.ctrl[:6], gripper).astype(np.float32)
        episode["obs"].append(obs)
        episode["act"].append(action)
        obs = task.step(action)
        viewer.sync()
        time.sleep(max(0, FRAME_SKIP * task.model.opt.timestep - (time.time() - start)))

if demos:
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save_demos(args.out, demos)
    print(f"saved {len(demos)} demos to {args.out}")
