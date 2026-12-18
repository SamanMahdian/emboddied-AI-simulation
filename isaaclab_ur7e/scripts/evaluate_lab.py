"""Success rate of a policy from lab_tasks (other robots than the UR7e).

    python scripts/evaluate_lab.py --task Panda-Tube-Rack-v0 --checkpoint logs/rsl_rl/panda_tube_rack/<run>/model_1499.pt --headless

Every env runs the same number of episodes. An episode is a success if the success check of the task
(env_cfg.success) is true at its end. env_cfg.measure returns more numbers per env, e.g. the error in mm, they are
taken at the same moment.
"""
import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=250)
parser.add_argument("--episodes", type=int, default=1000)
parser.add_argument("--seed", type=int, default=123)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lab_tasks  # noqa: E402, F401

env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs, env_cfg.seed, env_cfg.curriculum = args.num_envs, args.seed, None
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device=env.unwrapped.device)
base = env.unwrapped

per_env = math.ceil(args.episodes / base.num_envs)
episodes = torch.zeros(base.num_envs, dtype=torch.long, device=base.device)
success, numbers, ends, top_speed = [], [], [], torch.zeros(base.num_envs, device=base.device)
tops = {}  # numbers whose name starts with "top": largest value in the episode
first_success = torch.full((base.num_envs,), float("nan"), device=base.device)
speeds, times = [], []
obs = env.get_observations()
with torch.inference_mode():
    while (episodes < per_env).any():
        actions = policy(obs)
        # state right before the step, an env that finishes is reset inside the step
        ok, values = env_cfg.success(base), env_cfg.measure(base)
        top_speed = torch.maximum(top_speed, values.pop("speed"))
        for k in [k for k in values if k.startswith("top")]:
            tops[k] = torch.maximum(tops.get(k, torch.zeros_like(top_speed)), values[k])
            values[k] = tops[k]
        now = base.episode_length_buf * base.step_dt
        first_success = torch.where(ok & first_success.isnan(), now, first_success)
        obs, _, dones, _ = env.step(actions)
        finished = dones.bool() & (episodes < per_env)
        if finished.any():
            success.append(ok[finished])
            numbers.append({k: v[finished] for k, v in values.items()})
            speeds.append(top_speed[finished])
            times.append(first_success[finished])
            ends.append(torch.stack([base.termination_manager.get_term(t)[finished] for t in base.termination_manager.active_terms], dim=1))
        episodes += finished
        top_speed[dones.bool()], first_success[dones.bool()] = 0.0, float("nan")
        for v in tops.values():
            v[dones.bool()] = 0.0

success, ends, speeds, times = torch.cat(success), torch.cat(ends), torch.cat(speeds), torch.cat(times)
print(f"\ntask {args.task}, seed {args.seed}")
print(f"episodes {len(success)}, success {success.float().mean().item() * 100:.1f} %")
for k in numbers[0]:
    v = torch.cat([n[k] for n in numbers])
    print(f"{k}: median {v.median().item():.1f}, 90 % below {v.quantile(0.9).item():.1f}")
print(f"top speed per episode: median {speeds.median().item():.2f} m/s, 90 % below {speeds.quantile(0.9).item():.2f} m/s")
print(f"time until done: median {times[~times.isnan()].median().item() if (~times.isnan()).any() else float('nan'):.1f} s")
for i, t in enumerate(base.termination_manager.active_terms):
    print(f"ended by {t}: {ends[:, i].float().mean().item() * 100:.1f} %")
# app.close() hangs here with the DirectX 12 renderer, so exit directly
sys.stdout.flush()
os._exit(0)
