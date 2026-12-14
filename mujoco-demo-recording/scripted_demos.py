"""Generates beaker lift demonstrations with a scripted expert.

The expert is a waypoint follower with IK. To make the data less robotic,
each demo gets a random speed, random small grasp offsets and some jitter,
so no two demos look exactly the same.

    python scripted_demos.py --n 200 --out data/scripted_200.npz
"""
import argparse
import os

import numpy as np

from lift_task import MAX_STEPS, LiftTask, ik, save_demos


def expert_episode(task, rng):
    obs = task.reset(rng)
    beaker = task.data.body("beaker").xpos.copy()
    speed = rng.uniform(0.15, 0.30)                              # m/s
    grasp = beaker + np.append(rng.uniform(-0.005, 0.005, 2), rng.uniform(-0.01, 0.01))
    waypoints = [  # (tcp target, gripper, wait steps after arriving)
        (grasp + [0, 0, 0.12], 0, 0),
        (grasp, 0, 2),
        (grasp, 1, int(rng.integers(8, 14))),                    # close and wait
        (grasp + [0, 0, 0.18], 1, 200),                          # lift and hold
    ]
    tcp = task.data.site_xpos[task.tcp].copy()
    obs_list, act_list = [], []
    wp, wait = 0, 0
    while task.steps < MAX_STEPS:
        goal, grip, hold = waypoints[wp]
        delta = goal - tcp
        dist = np.linalg.norm(delta)
        step = speed * 0.05
        tcp = goal.copy() if dist < step else tcp + delta / dist * step
        if dist < 1e-3:
            wait += 1
            if wait > hold and wp < len(waypoints) - 1:
                wp, wait = wp + 1, 0
        q_target = ik.solve(task.model, task.data.ctrl[:6], tcp, task.down, iters=30)
        action = np.append(q_target - task.data.ctrl[:6] + rng.normal(0, 0.002, 6), grip).astype(np.float32)
        obs_list.append(obs)
        act_list.append(action)
        obs = task.step(action)
    return {"obs": np.array(obs_list), "act": np.array(act_list)}, task.lifted()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/scripted_200.npz")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    task = LiftTask()
    demos, tries = [], 0
    while len(demos) < args.n:
        demo, success = expert_episode(task, rng)
        tries += 1
        if success:  # keep only successful demos, like you would with real teleop data
            demos.append(demo)
        if len(demos) % 25 == 0 and success:
            print(f"{len(demos)} demos")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save_demos(args.out, demos)
    print(f"saved {len(demos)} demos to {args.out} (expert succeeded in {len(demos)}/{tries} tries)")
