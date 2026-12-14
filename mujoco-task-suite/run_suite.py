"""Run the scripted experts for every robot x task x perception error level.

    python run_suite.py                         # 100 episodes, noise 0/5/10/15/20 mm
    python run_suite.py --episodes 20 --noise 0

Writes results/suite.csv (one row per episode). Episode i uses seed i for
both robots, so both see the same object layouts and the same error directions.
"""
import argparse
import csv
import itertools
import os
import time
from multiprocessing import Pool

import numpy as np

from experts import EXPERTS
from suite_env import TASKS, Env

HERE = os.path.dirname(os.path.abspath(__file__))


def run(job):
    robot, task, noise, episodes = job
    env = Env(robot, task, noise_mm=noise)
    rows = []
    for ep in range(episodes):
        t0 = time.time()
        env.reset(np.random.default_rng(ep))
        EXPERTS[task](env)
        ok = env.success()
        rows.append({"robot": robot, "task": task, "noise_mm": noise, "episode": ep, "success": int(ok),
                     "err_mm": round(env.info.get("err_mm", np.nan), 2),
                     "drawer_open_mm": round(env.info.get("open_mm", np.nan), 1),
                     "sim_time_s": round(env.sim_time, 2), "wall_time_s": round(time.time() - t0, 3)})
    print(f"{robot:6s} {task:7s} noise {noise:4.0f} mm  {sum(r['success'] for r in rows)}/{episodes}", flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--robots", nargs="+", default=["ur7e", "panda"])
    parser.add_argument("--tasks", nargs="+", default=TASKS)
    parser.add_argument("--noise", nargs="+", type=float, default=[0, 5, 10, 15, 20])
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    parser.add_argument("--out", default=os.path.join(HERE, "results", "suite.csv"))
    args = parser.parse_args()

    jobs = [(r, t, n, args.episodes) for r, t, n in itertools.product(args.robots, args.tasks, args.noise)]
    with Pool(args.workers) as pool:
        rows = [row for result in pool.map(run, jobs) for row in result]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved {args.out} ({len(rows)} episodes)")
