"""Teaches a pouring policy to turn the beaker upright as soon as enough is poured.

    python scripts/teach_turn_back.py --checkpoint <model.pt> --headless                     # only test the rule
    python scripts/teach_turn_back.py --checkpoint <model.pt> --save <new.pt> --headless     # and teach it

With rewards alone the policy kept one fixed tilt (76 deg) and waited. The teacher is the same policy plus two rules for wrist_3:
from --creep_from on it tilts further (the controller limits the speed to --creep), and when the beads in the other beaker and in the air reach --stop, it turns the
beaker upright.
The policy then learns the actions of the teacher, from situations it gets into itself (DAgger).
"""
import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="UR7e-Beaker-Pour-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--save", default=None)
parser.add_argument("--stop", type=float, nargs="+", default=[8, 9, 10], help="beads; several values are split over the envs")
parser.add_argument("--creep", type=float, nargs="+", default=[0.05, 0.1, 0.15], help="rad/s, tilting speed while pouring")
parser.add_argument("--creep_from", type=float, default=50.0, help="deg, from here on it tilts slowly")
parser.add_argument("--num_envs", type=int, default=300)
parser.add_argument("--rounds", type=int, default=6, help="episodes per env for teaching")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import copy  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: E402

import ur7e_tasks  # noqa: E402, F401
from ur7e_tasks import mdp, pour_mdp  # noqa: E402

WRIST_3 = 5

env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs = args.num_envs
env_cfg.seed = 5
env_cfg.curriculum = None
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args.checkpoint)
base = env.unwrapped
student = runner.alg.policy
student.eval()  # keeps the observation normalization as it is
old = copy.deepcopy(student)
arm = base.action_manager.get_term("arm_action")
pairs = torch.tensor([(a, b) for a in args.stop for b in args.creep], device=base.device)
group = torch.arange(base.num_envs, device=base.device) % len(pairs)
stops, creeps = pairs[group].unbind(-1)
arm.pour_speed = creeps


def teacher(obs):
    actions = old.act_inference(obs).clone()
    flying = (1.0 - pour_mdp.beads_in(base, "object") - pour_mdp.beads_in(base, "receiver") - pour_mdp.beads_spilled(base))
    count = pour_mdp.poured(base) + (flying.clamp(min=0.0) * pour_mdp.BEADS).round()
    turn = (count >= stops) & (pour_mdp.poured(base) >= 1)
    data = base.scene["robot"].data
    j = arm._joint_ids[WRIST_3] if not isinstance(arm._joint_ids, slice) else WRIST_3
    upright = data.joint_pos[:, j] - pour_mdp.pour_angle(base) - data.default_joint_pos[:, j]  # action scale is 1
    tilt = torch.rad2deg(pour_mdp.pour_angle(base))
    creep = ~turn & (tilt > args.creep_from) & (tilt < 115) & (pour_mdp.lip_distance(base) < 0.08)
    slow = upright + math.radians(110)  # the controller limits the speed
    actions[:, WRIST_3] = torch.where(creep, slow, actions[:, WRIST_3])
    actions[:, WRIST_3] = torch.where(turn, upright, actions[:, WRIST_3])
    return actions, turn


def run(actor, collect=False):
    """One episode per env. Returns the observations and teacher actions, and prints the result."""
    with torch.inference_mode():
        obs, _ = env.reset()
    n, alive = base.num_envs, torch.ones(base.num_envs, dtype=torch.bool, device=base.device)
    ok, count, tilt, spilled = (torch.zeros(n, device=base.device) for _ in range(4))
    data = []
    with torch.inference_mode():
        for _ in range(int(base.max_episode_length)):
            target, turn = teacher(obs)
            if collect:
                data.append((obs["policy"][alive].clone(), target[alive].clone(), turn[alive].clone()))
            now = (pour_mdp.poured_right(base).float(), pour_mdp.poured(base),
                   torch.rad2deg(torch.acos(pour_mdp.axis_w(base)[:, 2].clamp(-1, 1))), pour_mdp.beads_spilled(base))
            for store, value in zip((ok, count, tilt, spilled), now):
                store[alive] = value[alive]
            obs, _, dones, _ = env.step(target if actor == "teacher" else student.act_inference(obs))
            alive &= ~dones.bool()
            if not alive.any():
                break
    for g, (s, c) in enumerate(pairs):
        m = group == g
        off = (count[m] - pour_mdp.TARGET).abs()
        print(f"RESULT {actor} stop {s.item():.0f} creep {c.item():.3f}: success {ok[m].mean() * 100:.1f} %, within 10 ml {(off <= 1).float().mean() * 100:.1f} %, "
              f"mean {count[m].mean() * 10:.0f} ml, tilt at the end {tilt[m].median():.0f} deg, spilled in {(spilled[m] > 0).float().mean() * 100:.1f} %", flush=True)
    return [torch.cat(x) for x in zip(*data)] if collect else None


first = run("teacher", collect=args.save is not None)
if args.save:
    assert len(pairs) == 1, "teach one --stop and one --creep value"
    sets = [first]
    optimizer = torch.optim.Adam(student.actor.parameters(), lr=3e-4)
    for r in range(args.rounds):
        obs_all, act_all, turn_all = (torch.cat(x).clone() for x in zip(*sets))
        with torch.no_grad():
            obs_all = student.actor_obs_normalizer(obs_all)
        share = turn_all.float().mean().clamp(0.01, 0.99)
        weight = torch.where(turn_all, 0.5 / share, 0.5 / (1 - share)).unsqueeze(-1)
        for step in range(4000):
            i = torch.randint(len(obs_all), (4096,), device=obs_all.device)
            loss = (weight[i] * (student.actor(obs_all[i]) - act_all[i]).square()).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"RESULT round {r}: {len(obs_all)} samples, loss {loss.item():.5f}", flush=True)
        sets.append(run("student", collect=True))
    ckpt = torch.load(args.checkpoint, weights_only=False, map_location="cpu")
    ckpt["model_state_dict"] = {k: v.cpu() for k, v in student.state_dict().items()}
    ckpt["optimizer_state_dict"]["state"] = {}  # the old momentum does not fit any more
    torch.save(ckpt, args.save)
    print("RESULT saved", args.save)
sys.stdout.flush()
os._exit(0)
