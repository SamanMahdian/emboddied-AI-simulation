"""Scripted tube transfer without a policy, to check the scene, the grasp and the rewards.

    python scripts/check_tube.py --headless
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lab_tasks import tube_mdp as mdp  # noqa: E402
from lab_tasks.tube_env_cfg import PandaTubeEnvCfg  # noqa: E402

cfg = PandaTubeEnvCfg()
cfg.scene.num_envs, cfg.seed, cfg.curriculum = args.num_envs, 1, None
cfg.episode_length_s = 100.0
env = ManagerBasedRLEnv(cfg)
env.reset()
env.step(torch.zeros(args.num_envs, 4, device=env.device) + torch.tensor([0, 0, 0, 1.0], device=env.device))
print("start: tool", mdp.tool_pos(env)[0].tolist(), "tube tilt ok", (mdp.tube_axis(env)[:, 2] > 0.99).float().mean().item())


def move(goal, steps, gripper, name):
    """goal() gives the remaining way of the tool."""
    lost = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for _ in range(steps):
        a = torch.full((env.num_envs, 4), gripper, device=env.device)
        a[:, :3] = (goal() * 4.0 / 0.2).clamp(-1, 1)
        _, _, terminated, _, _ = env.step(a)
        lost |= terminated
    r = {n: round(env.reward_manager._step_reward[:, i].mean().item(), 1) for i, n in enumerate(env.reward_manager.active_terms)}
    print(f"{name:8s} left {goal().norm(dim=-1).median().item() * 1000:5.1f} mm, tube up {mdp.height(env).median().item() * 1000:5.1f} mm, to hole "
          f"{mdp.hole_distance(env).median().item() * 1000:5.1f} mm, lost {lost.float().mean().item():.2f}, sum {sum(r.values()):.0f} {r}", flush=True)


up = torch.tensor([0.0, 0.0, 1.0], device=env.device)
move(lambda: mdp.cap_from_tool(env) + 0.06 * up, 60, 1.0, "above")
move(lambda: mdp.cap_from_tool(env), 35, 1.0, "down")
move(lambda: mdp.cap_from_tool(env), 15, -1.0, "close")
move(lambda: (mdp.CLEAR + 0.02 - mdp.height(env)).unsqueeze(-1) * up, 40, -1.0, "lift")
move(lambda: mdp.hole_from_tube(env) * (1 - up) + (mdp.CLEAR + 0.02 - mdp.height(env)).unsqueeze(-1) * up, 90, -1.0, "carry")
move(lambda: mdp.hole_from_tube(env), 50, -1.0, "insert")
move(lambda: 0.0 * up.expand(env.num_envs, 3), 10, 1.0, "open")
move(lambda: mdp.cap_from_tool(env) + 0.08 * up, 40, 1.0, "away")
print(f"placed {mdp.tube_placed(env).float().mean().item() * 100:.0f} %")
sys.stdout.flush()
os._exit(0)
