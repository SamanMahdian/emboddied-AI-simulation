"""Teach a lab task with DAgger: the policy acts, scripted rules (env_cfg.teacher, e.g. lab_tasks/handover_teacher.py)
say what would have been right.

    python scripts/teach_lab.py --task OpenArm-Handover-v0 --save logs/handover_taught.pt --headless
    python scripts/teach_lab.py --task OpenArm-Handover-v0 --rounds 0 --headless        # only test the teacher

In the first round the teacher acts alone, after that the policy acts in a growing share of the envs. So it also sees
situations that only come from its own mistakes, with the right answer.
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="OpenArm-Handover-v0")
parser.add_argument("--rounds", type=int, default=10)
parser.add_argument("--epochs", type=int, default=6)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--seed", type=int, default=11)
parser.add_argument("--init_from", default=None)
parser.add_argument("--noise", type=float, default=0.1, help="random motion added to the teacher")
parser.add_argument("--save", required=True)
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

TASK = args.task
env_cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
agent_cfg = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs, env_cfg.seed, env_cfg.curriculum = args.num_envs, args.seed, None
teacher = env_cfg.teacher
env = RslRlVecEnvWrapper(gym.make(TASK, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
if args.init_from:
    runner.load(args.init_from, load_optimizer=False)
policy, base = runner.alg.policy, env.unwrapped
steps = base.max_episode_length
optimizer = torch.optim.Adam(policy.actor.parameters(), lr=1e-3)
seen, right_answers = [], []


def play(student_share):
    """One episode in every env. Returns the success rate of the envs where the policy / the teacher acted."""
    with torch.inference_mode():
        obs, _ = env.reset()
    student = torch.rand(base.num_envs, device=base.device) < student_share
    ok = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
    over = torch.zeros_like(ok)
    with torch.inference_mode():
        for _ in range(steps - 1):
            answer = teacher(base)
            if args.rounds:
                seen.append(obs["policy"][~over].cpu())  # in normal memory: on the GPU they filled the 8 GB
                right_answers.append(answer[~over].cpu())
            action = torch.where(student.unsqueeze(-1), policy.act_inference(obs), answer)
            # some noise for the teacher, so it also shows how to correct small errors
            action += args.noise * torch.randn_like(action) * (~student).unsqueeze(-1)
            obs, _, done, _ = env.step(action)
            over |= done.bool()
            ok = env_cfg.success(base) & ~over
    rate = lambda mask: ok[mask].float().mean().item() * 100 if mask.any() else float("nan")  # noqa: E731
    return rate(student), rate(~student)


if args.rounds == 0:
    print(f"teacher alone: {play(0.0)[1]:.1f} % success")
for k in range(args.rounds):
    share = 0.0 if k == 0 and not args.init_from else min(1.0, 0.5 + 0.1 * k)
    by_policy, by_teacher = play(share)
    x, y = torch.cat(seen), torch.cat(right_answers)
    if k == 0 and not args.init_from:
        policy.actor_obs_normalizer.train()
        for part in x.split(50000):
            policy.actor_obs_normalizer.update(part.to(base.device))
        policy.actor_obs_normalizer.eval()
    for group in optimizer.param_groups:
        group["lr"] = 1e-3 * (1.0 - 0.9 * k / args.rounds)
    for _ in range(args.epochs):
        order = torch.randperm(len(x))
        total = 0.0
        for idx in order.split(8192):
            out = policy.actor(policy.actor_obs_normalizer(x[idx].to(base.device)))
            loss = (out - y[idx].to(base.device)).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
    print(f"round {k}: policy acted in {share * 100:.0f} % of the envs: {by_policy:.1f} % success, teacher {by_teacher:.1f} %, "
          f"{len(x)} examples, error {total / len(x):.4f}", flush=True)
    policy.std.data[:] = 0.1
    torch.save({"model_state_dict": policy.state_dict(), "optimizer_state_dict": runner.alg.optimizer.state_dict(), "iter": 0, "infos": None}, args.save)
if args.rounds:
    print(f"policy alone: {play(1.0)[0]:.1f} % success, saved to {args.save}")
sys.stdout.flush()
os._exit(0)
