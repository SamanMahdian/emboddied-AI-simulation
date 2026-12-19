"""Teaches the finished pouring policy to pour into a beaker that stands 39 mm higher, on the balance.

    python scripts/teach_pour_higher.py --teacher policies/ur7e_pouring.pt --headless                          # only test the teacher
    python scripts/teach_pour_higher.py --teacher policies/ur7e_pouring.pt --student logs/start_weigh_pour.pt --save logs/pour_taught.pt --headless

More PPO training lost the precision of the old policy: the beaker leaned back and the beads landed 7 cm beside the other
beaker. So the teacher is the old policy with a trick. As soon as the beaker leaves the table, everything the policy sees is shifted
down by up to 39 mm (positions, and the joint angles that belong to them), and its joint targets are shifted up again by the same
amount. The shift uses the Jacobian of the arm. The old policy then thinks it pours on the table.
The beaker on the balance also stands up to 5 cm further away than in the old training, and there the old policy pours beside it. A second rule
moves the lip back to the place where the old policy pours well (--gain).
The student sees the real values and learns the actions of the teacher, from situations it gets into itself (DAgger).
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="UR7e-Weigh-Pour-Beads-v0")
parser.add_argument("--teacher", required=True)
parser.add_argument("--student", default=None)
parser.add_argument("--save", default=None)
parser.add_argument("--num_envs", type=int, default=300)
parser.add_argument("--rounds", type=int, default=6, help="episodes per env for teaching")
parser.add_argument("--steps", type=int, default=8000, help="gradient steps per round")
parser.add_argument("--gain", type=float, default=1.0, help="how strongly the teacher corrects the place of the lip")
parser.add_argument("--seed", type=int, default=5)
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
from ur7e_tasks import balance, mdp, pour_mdp, weigh_skills  # noqa: E402

# observations: 0-5 joints, 15 TCP z, 18 beaker z, 19-24 last arm action, 31 other beaker z, 34 lip above the other beaker
env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs, env_cfg.seed, env_cfg.curriculum = args.num_envs, args.seed, None
env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args.teacher, load_optimizer=False)
base = env.unwrapped
student = runner.alg.policy
student.eval()
old = copy.deepcopy(student)
if args.student:
    runner.load(args.student, load_optimizer=False)
    student.eval()
arm = base.action_manager.get_term("arm_action")
robot = base.scene["robot"]


def joint_shift(offset):
    """Joint angles that move the TCP by this much without turning it (m, one xyz per env)."""
    jac = robot.root_physx_view.get_jacobians()[:, arm._flange - 1][:, :, arm._joint_ids].clone()
    jac[:, :3] = arm.tcp_jacobian()
    move = torch.zeros(base.num_envs, 6, 1, device=base.device)
    move[:, :3, 0] = offset
    eye = 1e-4 * torch.eye(6, device=base.device)
    return (jac.transpose(1, 2) @ torch.linalg.solve(jac @ jac.transpose(1, 2) + eye, move)).squeeze(-1)


def teacher(obs):
    """Old policy in a world that is shifted down."""
    seen = obs["policy"].clone()
    up = balance.HEIGHT * (mdp.beaker_height(base) / 0.06).clamp(0.0, 1.0)
    zero = torch.zeros_like(up)
    shift = joint_shift(torch.stack([zero, zero, up], dim=-1))
    seen[:, 0:6] -= shift
    seen[:, 15] -= up
    seen[:, 18] -= up
    seen[:, 19:25] -= shift / arm._scale
    seen[:, 31] -= balance.HEIGHT
    seen[:, 34] += balance.HEIGHT - up
    actions = old.actor(old.actor_obs_normalizer(seen)).clone()
    actions[:, :6] += shift / arm._scale
    # over the other beaker: the lip belongs 38 mm before the middle (pouring side) and 10 mm closer to the robot, as with the old policy
    side, tool = pour_mdp.pour_side(base), mdp.tool_axis_w(base)
    goal = base.scene["receiver"].data.root_pos_w - 0.038 * side - 0.010 * tool
    off = goal - pour_mdp.lip_pos_w(base)
    off[:, 2] = 0.0
    there = ((0.10 - off.norm(dim=-1)) / 0.04).clamp(0.0, 1.0) * (mdp.beaker_height(base) > 0.1)
    actions[:, :6] += joint_shift(args.gain * there.unsqueeze(-1) * off.clamp(-0.04, 0.04)) / arm._scale
    return actions


def run(actor, collect=False):
    """One episode per env. Returns the observations and teacher actions, and prints the result."""
    with torch.inference_mode():
        obs, _ = env.reset()
    n = base.num_envs
    alive = torch.ones(n, dtype=torch.bool, device=base.device)
    ok, count, spilled, tilt = (torch.zeros(n, device=base.device) for _ in range(4))
    data = []
    with torch.inference_mode():
        for _ in range(int(base.max_episode_length)):
            target = teacher(obs)
            if collect:
                data.append((obs["policy"][alive].clone(), target[alive].clone(), (pour_mdp.enough(base) > 0)[alive].clone()))
            now = (weigh_skills.poured(base).float(), pour_mdp.poured(base), pour_mdp.beads_spilled(base),
                   torch.rad2deg(torch.acos(pour_mdp.axis_w(base)[:, 2].clamp(-1, 1))))
            for store, value in zip((ok, count, spilled, tilt), now):
                store[alive] = value[alive]
            obs, _, dones, _ = env.step(target if actor == "teacher" else student.act_inference(obs))
            alive &= ~dones.bool()
            if not alive.any():
                break
    off = (count - pour_mdp.TARGET).abs()
    ends = {k: int(base.termination_manager.get_term(k).sum()) for k in base.termination_manager.active_terms}
    print(f"RESULT {actor}: success {ok.mean() * 100:.1f} %, within 10 ml {(off <= 1).float().mean() * 100:.1f} %, mean {count.mean() * 10:.0f} ml, "
          f"spilled in {(spilled > 0).float().mean() * 100:.1f} %, tilt at the end {tilt.median():.0f} deg, last step {ends}", flush=True)
    return [torch.cat(x) for x in zip(*data)] if collect else None


first = run("teacher", collect=args.save is not None)
if args.save:
    sets = [first, run("student", collect=True)]
    optimizer = torch.optim.Adam(student.actor.parameters(), lr=1e-3)
    for r in range(args.rounds):
        obs_all, act_all, turn_all = (torch.cat(x).clone() for x in zip(*sets))
        with torch.no_grad():
            obs_all = student.actor_obs_normalizer(obs_all)
        share = turn_all.float().mean().clamp(0.01, 0.99)
        weight = torch.where(turn_all, 0.5 / share, 0.5 / (1 - share)).unsqueeze(-1)
        for group in optimizer.param_groups:
            group["lr"] = 1e-3 if r < args.rounds - 2 else 2e-4
        for step in range(args.steps):
            i = torch.randint(len(obs_all), (4096,), device=obs_all.device)
            loss = (weight[i] * (student.actor(obs_all[i]) - act_all[i]).square()).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"RESULT round {r}: {len(obs_all)} samples, loss {loss.item():.5f}", flush=True)
        sets.append(run("student", collect=True))
    ckpt = torch.load(args.student or args.teacher, weights_only=False, map_location="cpu")
    ckpt["model_state_dict"] = {k: v.cpu() for k, v in student.state_dict().items()}
    ckpt["optimizer_state_dict"] = {}
    torch.save(ckpt, args.save)
    print("RESULT saved", args.save)
sys.stdout.flush()
os._exit(0)
