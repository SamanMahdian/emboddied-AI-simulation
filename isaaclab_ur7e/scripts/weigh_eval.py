"""Success rate of one weighing skill, and saves the end states as start states for the next skill.

    python scripts/weigh_eval.py --task UR7e-Weigh-Place-v0 --checkpoint <model.pt> --save logs/weigh_after_place.pt --headless
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", required=True)
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--num_envs", type=int, default=500)
parser.add_argument("--rounds", type=int, default=2, help="episodes per env")
parser.add_argument("--seed", type=int, default=123)
parser.add_argument("--hold", type=int, default=15, help="success has to last this many steps, then the skill counts as finished")
parser.add_argument("--save", default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: E402

import ur7e_tasks  # noqa: E402, F401
from ur7e_tasks import weigh_skills  # noqa: E402

env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs, env_cfg.seed, env_cfg.curriculum = args.num_envs, args.seed, None
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args.checkpoint, load_optimizer=False)
policy = runner.get_inference_policy(device=env.unwrapped.device)
base = env.unwrapped
success = weigh_skills.SUCCESS[args.task.split("-")[2].lower()]
names = [n for n in ("object", "receiver", "other", "balance") if n in base.scene.keys()]

n, dev = base.num_envs, base.device
end_beads = []
last = torch.zeros(n, device=dev)
total, good, times, states, causes, speeds = 0, 0, [], [], {}, []
with torch.inference_mode():
    for _ in range(args.rounds):
        obs, _ = env.reset()
        held = torch.zeros(n, device=dev)
        running = torch.ones(n, dtype=torch.bool, device=dev)
        top = torch.zeros(n, device=dev)
        for step in range(int(base.max_episode_length) - 1):
            obs, _, dones, _ = env.step(policy(obs))
            ended = dones.bool() & running
            for name in base.termination_manager.active_terms:
                causes[name] = causes.get(name, 0) + int((ended & base.termination_manager.get_term(name)).sum())
            running &= ~dones.bool()
            top = torch.maximum(top, torch.where(running, weigh_skills.mdp.tcp_speed(base), 0.0))
            if "Pour" in args.task:
                last = torch.where(running, weigh_skills.pour_mdp.poured(base), last)
            held = torch.where(success(base) & running, held + 1, 0.0)
            now = (held >= args.hold).nonzero().flatten()
            if len(now):
                good += len(now)
                times += [step * base.step_dt] * len(now)
                speeds.append(top[now])
                states.append(weigh_skills.weigh_mdp.save_states(base, now, names))
                running[now] = False
            if not running.any():
                break
        causes["not finished in time"] = causes.get("not finished in time", 0) + int(running.sum())
        total += n
        if "Pour" in args.task:
            end_beads += last.tolist()
times = torch.tensor(times or [0.0])
print(f"\nRESULT {args.task}: {total} episodes, success {good / total * 100:.1f} %, ended by {causes}")
if "Pour" in args.task:
    count = torch.tensor(end_beads).long()
    print(f"RESULT beads in the other beaker at the end (0, 1, 2, ...): {torch.bincount(count).tolist()}")
print(f"RESULT time until finished: median {times.median():.1f} s, slowest {times.max():.1f} s, top speed {torch.cat(speeds).max().item() if speeds else 0:.2f} m/s")
if args.save and states:
    bank = {k: torch.cat([s[k] for s in states]).cpu() for k in states[0]}
    torch.save(bank, args.save)
    print(f"RESULT saved {len(bank['joints'])} end states to {args.save}")
sys.stdout.flush()
os._exit(0)
