"""Video of a policy from lab_tasks with two cameras: one for the whole robot, one close up.

    python scripts/record_lab.py --task Panda-Tube-Rack-Play-v0 --checkpoint <model.pt> --out videos --headless

Without --checkpoint the robot stands still, to check the cameras (add --steps 20).
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--out", default="videos")
parser.add_argument("--steps", type=int, default=600, help="policy steps")
parser.add_argument("--seed", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lab_tasks  # noqa: E402, F401

VIEWS = ["view_far", "view_near"]
env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
env_cfg.seed, env_cfg.curriculum = args.seed, None
env = gym.make(args.task, cfg=env_cfg)
base = env.unwrapped
for name in VIEWS:
    # Isaac Lab 2.3.2 needs a newer Warp here than the one in Isaac Sim 5.0, so read the camera poses from USD
    base.scene[name]._view._use_fabric = False
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
policy = None
if args.checkpoint:
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=base.device)

os.makedirs(args.out, exist_ok=True)
fps = 25
every = max(1, round(1 / (fps * base.step_dt)))
writer = imageio.get_writer(f"{args.out}/video.mp4", fps=fps, quality=8, macro_block_size=8)
obs, good, done = env.get_observations(), 0, 0
with torch.no_grad():
    for step in range(args.steps):
        actions = policy(obs) if policy else torch.zeros(1, base.action_manager.total_action_dim, device=base.device)
        ok = env_cfg.success(base)
        obs, _, dones, _ = env.step(actions)
        good, done = good + int((dones.bool() & ok).sum()), done + int(dones.sum())
        if step < 5 or step % every:  # the first frames are still dark
            continue
        views = [cv2.resize(base.scene[n].data.output["rgb"][0, ..., :3].cpu().numpy(), (960, 720), interpolation=cv2.INTER_AREA) for n in VIEWS]
        frame = np.hstack(views)
        writer.append_data(frame)
writer.close()
imageio.imwrite(f"{args.out}/last.png", frame)
print(f"saved to {args.out}, finished episodes {done}, successful {good}, success at the end {bool(env_cfg.success(base)[0])}")
sys.stdout.flush()
os._exit(0)
