"""Scripted handover without a policy, to check the scene and the grasps of the two-arm robot.

    python scripts/check_handover.py --headless [--video <folder>]
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--video", default=None)
parser.add_argument("--save", default=None, help="file for states on the way, the training starts some episodes from them")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = args.video is not None
app = AppLauncher(args).app

import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lab_tasks import handover_mdp as mdp  # noqa: E402
from lab_tasks.handover_env_cfg import OpenArmHandoverEnvCfg, OpenArmHandoverEnvCfg_PLAY  # noqa: E402
from lab_tasks.handover_scene import ORIENTATION  # noqa: E402

cfg = OpenArmHandoverEnvCfg_PLAY() if args.video else OpenArmHandoverEnvCfg()
cfg.seed, cfg.curriculum, cfg.episode_length_s = 1, None, 100.0
if not args.video:
    cfg.scene.num_envs = args.num_envs
env = ManagerBasedRLEnv(cfg)
if args.video:
    for name in ["view_far", "view_near"]:
        env.scene[name]._view._use_fabric = False
env.reset()
N, frames, states = env.num_envs, [], []
up = torch.tensor([0.0, 0.0, 1.0], device=env.device)
still = torch.zeros(N, 3, device=env.device)
back = {s: mdp.quat_apply(torch.tensor(q, device=env.device).repeat(N, 1), (-up).repeat(N, 1)) for s, q in ORIENTATION.items()}
home = {s: torch.tensor(p, device=env.device) for s, p in mdp.START.items()}


def move(name, steps, left, right, grip):
    lost = torch.zeros(N, dtype=torch.bool, device=env.device)
    for i in range(steps):
        a = torch.cat([(left() * 20).clamp(-1, 1), (right() * 20).clamp(-1, 1), torch.tensor(grip, device=env.device).repeat(N, 1)], dim=1)
        _, _, terminated, _, _ = env.step(a)
        lost |= terminated
        if args.save and i % 5 == 0:
            states.append(mdp.save_state(env))
        if args.video:
            frames.append(np.hstack([env.scene[n].data.output["rgb"][0, ..., :3].cpu().numpy()[::2, ::2] for n in ["view_far", "view_near"]]))
    print(f"{name:8s} left tool to go {left().norm(dim=-1).median() * 1000:5.1f}, right {right().norm(dim=-1).median() * 1000:5.1f} mm, tube up {mdp.height(env).median() * 1000:5.1f}, "
          f"to hole {mdp.hole_distance(env).median() * 1000:5.1f} mm, tilt cos {mdp.tube_axis(env)[:, 2].median():.3f}, holds L {mdp.holds(env, 'left').float().mean():.2f} "
          f"R {mdp.holds(env, 'right').float().mean():.2f}, handed {mdp.handed_over(env).float().mean():.2f}, lost {lost.float().mean():.2f}", flush=True)


def L(d=0.0):
    return lambda: mdp.grasp_from_tool(env, "left") + d * back["left"]


def RR(d=0.0):
    return lambda: mdp.grasp_from_tool(env, "right") + d * back["right"]


def home_of(s):
    return lambda: home[s] - mdp.tool(env, s)


def none():
    return still


def meet():
    return mdp.meet_from_tube(env)


move("start", 2, home_of("left"), home_of("right"), [1.0, 1.0])
move("above", 50, L(0.07), home_of("right"), [1.0, 1.0])
move("down", 40, L(), home_of("right"), [1.0, 1.0])
move("close", 15, none, home_of("right"), [-1.0, 1.0])
move("lift", 40, lambda: (mdp.CLEAR + 0.02 - mdp.height(env)).unsqueeze(-1) * up, home_of("right"), [-1.0, 1.0])
move("meet", 70, meet, home_of("right"), [-1.0, 1.0])
move("r near", 50, meet, RR(0.07), [-1.0, 1.0])
move("r on", 40, meet, RR(), [-1.0, 1.0])
move("r close", 15, none, none, [-1.0, -1.0])
move("l open", 12, none, none, [1.0, -1.0])
move("l away", 30, L(0.10), none, [1.0, -1.0])
move("carry", 90, home_of("left"), lambda: mdp.hole_from_tube(env) * (1 - up) + (mdp.CLEAR + 0.02 - mdp.height(env)).unsqueeze(-1) * up, [1.0, -1.0])
move("insert", 50, home_of("left"), lambda: mdp.hole_from_tube(env), [1.0, -1.0])
move("r open", 12, home_of("left"), none, [1.0, 1.0])
move("r away", 40, home_of("left"), RR(0.10), [1.0, 1.0])
print(f"placed {mdp.tube_placed(env).float().mean().item() * 100:.0f} %")
if args.save:
    good = mdp.tube_placed(env)  # only from handovers that worked
    torch.save({k: torch.cat([s[k][good] for s in states]).cpu() for k in states[0]}, args.save)
    print(f"saved {len(states) * int(good.sum())} states")
if args.video:
    os.makedirs(args.video, exist_ok=True)
    imageio.mimwrite(f"{args.video}/handover_script.mp4", frames, fps=25, quality=8, macro_block_size=8)
    for i in range(0, len(frames), 60):
        imageio.imwrite(f"{args.video}/f{i:04d}.png", frames[i])
sys.stdout.flush()
os._exit(0)
