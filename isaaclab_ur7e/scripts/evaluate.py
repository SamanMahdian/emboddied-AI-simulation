"""Success rate of a trained policy.

    python scripts/evaluate.py --task UR7e-Beaker-Lift-v0 --checkpoint logs/rsl_rl/ur7e_beaker_lift/<run>/model_1499.pt --headless

Every env runs the same number of episodes (rounded up to reach --episodes),
so short failed episodes are not counted more often. An episode counts as a
success if the task's success check is true at the end of the episode:
  reach       TCP within 2 cm of the goal
  lift        beaker > 10 cm up, within 3 cm of the goal point and upright (tilt < 18 deg)
  pick/place  beaker standing within 2 cm of the spot, upright, gripper open
Extra options for the robustness study (beaker-lift-robustness):
  --beaker-mass 0.25   --beaker-friction 0.4   --pos-noise 0.02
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
parser.add_argument("--beaker-mass", type=float, default=None)
parser.add_argument("--beaker-friction", type=float, default=None)
parser.add_argument("--pos-noise", type=float, default=None, help="beaker position noise, m (uniform +-)")
parser.add_argument("--csv", default=None, help="append a result row to this csv")
parser.add_argument("--label", default="", help="name for the csv row, e.g. the condition")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaaclab.utils.noise import UniformNoiseCfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: E402

import ur7e_tasks  # noqa: E402, F401
from ur7e_tasks import mdp  # noqa: E402

env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs = args.num_envs
env_cfg.seed = args.seed
env_cfg.curriculum = None

# fixed test conditions instead of random ones
if args.beaker_mass is not None:
    env_cfg.scene.object.spawn.mass_props.mass = args.beaker_mass
    if hasattr(env_cfg.events, "beaker_mass"):
        env_cfg.events.beaker_mass = None
if args.beaker_friction is not None:
    env_cfg.scene.object.spawn.physics_material.static_friction = args.beaker_friction
    env_cfg.scene.object.spawn.physics_material.dynamic_friction = args.beaker_friction
    if hasattr(env_cfg.events, "beaker_friction"):
        env_cfg.events.beaker_friction = None
if args.pos_noise is not None:
    n = args.pos_noise
    env_cfg.observations.policy.beaker_pos.noise = UniformNoiseCfg(n_min=-n, n_max=n) if n > 0 else None
    env_cfg.observations.policy.enable_corruption = True

env = gym.make(args.task, cfg=env_cfg)
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
runner.load(args.checkpoint)
policy = runner.get_inference_policy(device=env.unwrapped.device)
base = env.unwrapped


def goal_distance():
    if "Reach" in args.task:
        return mdp.tcp_goal_distance(base, "ee_pose")
    return torch.norm(mdp.command_pos_w(base, "object_pose") - base.scene["object"].data.root_pos_w, dim=-1)


def success_now():
    if "Reach" in args.task:
        return goal_distance() < 0.02
    if "PickPlace" in args.task:
        return mdp.beaker_placed(base, "object_pose").bool()
    lifted = mdp.beaker_height(base) > 0.10
    return lifted & (goal_distance() < 0.03) & (mdp.beaker_upright(base) > 0.95)


obs = env.get_observations()
ok_before_reset = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
per_env = math.ceil(args.episodes / base.num_envs)
episodes = torch.zeros(base.num_envs, dtype=torch.long, device=base.device)
done_count, success_count = 0, 0
errors, fell = [], 0  # distance to the goal at the end of each episode
with torch.inference_mode():
    while (episodes < per_env).any():
        actions = policy(obs)
        # state right before the step, so we still have it for envs that reset in this step
        ok_before_reset = success_now()
        dist = goal_distance()
        obs, _, dones, _ = env.step(actions)
        finished = dones.bool() & (episodes < per_env)
        episodes += finished
        done_count += int(finished.sum())
        success_count += int((finished & ok_before_reset).sum())
        errors.append(dist[finished])
        if "beaker_fell" in base.termination_manager.active_terms:
            fell += int((finished & base.termination_manager.get_term("beaker_fell")).sum())

print(f"\ntask {args.task}")
print(f"episodes {done_count}, success {success_count / done_count * 100:.1f} %")
errors = torch.cat(errors) * 1000
print(f"distance to goal at the end: median {errors.median().item():.1f} mm, 90 % below {errors.quantile(0.9).item():.1f} mm")
print(f"beaker tipped over: {fell / done_count * 100:.1f} %")
print(f"mass={args.beaker_mass} friction={args.beaker_friction} pos_noise={args.pos_noise}")

if args.csv:
    new = not os.path.exists(args.csv)
    with open(args.csv, "a") as f:
        if new:
            f.write("label,task,checkpoint,episodes,success_pct\n")
        f.write(f"{args.label},{args.task},{args.checkpoint},{done_count},{success_count / done_count * 100:.1f}\n")
# app.close() hangs here with the DirectX 12 renderer, so exit directly
sys.stdout.flush()
os._exit(0)
