"""Success rate of a trained policy.

    python scripts/evaluate.py --task UR7e-Beaker-Lift-v0 --checkpoint logs/rsl_rl/ur7e_beaker_lift/<run>/model_1499.pt --headless

Every env runs the same number of episodes (rounded up to reach --episodes),
so short failed episodes are not counted more often. An episode counts as a
success if the task's success check is true at the end of the episode:
  reach       TCP within 2 cm of the goal
  lift        beaker > 10 cm up, within 3 cm of the goal point and upright (tilt < 18 deg)
  pick/place  beaker standing within 2 cm of the spot, upright, gripper open
  obstacle, side   same as pick/place, and the barrier was never touched (> 1 N) in the episode
  pour        9 to 11 beads (100 ml +- 10 ml) in the other beaker, none spilled, both beakers upright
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
from ur7e_tasks import mdp, pour_mdp  # noqa: E402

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


POUR = "Pour" in args.task
OBSTACLE = "Obstacle" in args.task or "Side" in args.task
touched = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)  # barrier contact in this episode
top_speed = torch.zeros(base.num_envs, device=base.device)
top_tilt = torch.zeros(base.num_envs, device=base.device)  # of the beaker while it is in the air, degrees
clearance = torch.full((base.num_envs,), float("inf"), device=base.device)  # beaker bottom above the barrier top


def goal_distance():
    if POUR:
        return pour_mdp.lip_distance(base)
    if "Reach" in args.task:
        return mdp.tcp_goal_distance(base, "ee_pose")
    return torch.norm(mdp.command_pos_w(base, "object_pose") - base.scene["object"].data.root_pos_w, dim=-1)


def success_now():
    if POUR:
        return pour_mdp.poured_right(base)
    if "Reach" in args.task:
        return goal_distance() < 0.02
    if "PickPlace" in args.task:
        return mdp.beaker_placed(base, "object_pose").bool()
    if OBSTACLE:
        return mdp.beaker_placed(base, "object_pose").bool() & ~touched
    lifted = mdp.beaker_height(base) > 0.10
    return lifted & (goal_distance() < 0.03) & (mdp.beaker_upright(base) > 0.95)


obs = env.get_observations()
ok_before_reset = torch.zeros(base.num_envs, dtype=torch.bool, device=base.device)
per_env = math.ceil(args.episodes / base.num_envs)
episodes = torch.zeros(base.num_envs, dtype=torch.long, device=base.device)
done_count, success_count = 0, 0
errors, fell = [], 0  # distance to the goal at the end of each episode
beads, spilled, end_tilt, outside, knocked = [], [], [], [], 0
touches, placed, speeds, clearances, tilts = 0, 0, [], [], []
with torch.inference_mode():
    while (episodes < per_env).any():
        actions = policy(obs)
        # state right before the step, so we still have it for envs that reset in this step
        if OBSTACLE:
            # the sensor shows a wrong contact before the first step of the simulation
            touched |= (mdp.barrier_contact(base) > 0) & (base.episode_length_buf > 0)
            top_speed = torch.maximum(top_speed, mdp.tcp_speed(base))
            tilt = torch.rad2deg(torch.acos(mdp.beaker_upright(base).clamp(-1.0, 1.0)))
            top_tilt = torch.maximum(top_tilt, torch.where(mdp.beaker_height(base) > 0.02, tilt, 0.0))
            beaker_y = base.scene["object"].data.root_pos_w[:, 1] - base.scene.env_origins[:, 1]
            over = beaker_y.abs() < 0.045  # beaker radius + half the barrier
            height = mdp.beaker_height(base) - env_cfg.scene.barrier.spawn.size[2]
            clearance = torch.where(over, torch.minimum(clearance, height), clearance)
            placed_now = mdp.beaker_placed(base, "object_pose").bool()
        if POUR:
            top_speed = torch.maximum(top_speed, mdp.tcp_speed(base))
            beads_now, spilled_now = pour_mdp.poured(base), (pour_mdp.beads_spilled(base) * pour_mdp.BEADS).round()
            outside_now = ((1.0 - pour_mdp.beads_in(base, "object") - pour_mdp.beads_in(base, "receiver")) * pour_mdp.BEADS).round()
            tilt_now = torch.rad2deg(torch.acos(pour_mdp.axis_w(base)[:, 2].clamp(-1.0, 1.0)))
        ok_before_reset = success_now()
        dist = goal_distance()
        obs, _, dones, _ = env.step(actions)
        finished = dones.bool() & (episodes < per_env)
        episodes += finished
        done_count += int(finished.sum())
        success_count += int((finished & ok_before_reset).sum())
        errors.append(dist[finished])
        if OBSTACLE:
            touches += int((finished & touched).sum())
            placed += int((finished & placed_now).sum())
            speeds.append(top_speed[finished])
            clearances.append(clearance[finished])
            tilts.append(top_tilt[finished])
            top_tilt[dones.bool()] = 0.0
            touched[dones.bool()], top_speed[dones.bool()], clearance[dones.bool()] = False, 0.0, float("inf")
        if POUR:
            beads.append(beads_now[finished])
            spilled.append(spilled_now[finished])
            end_tilt.append(tilt_now[finished])
            outside.append(outside_now[finished])
            speeds.append(top_speed[finished])
            top_speed[dones.bool()] = 0.0
        if "beaker_fell" in base.termination_manager.active_terms:
            fell += int((finished & base.termination_manager.get_term("beaker_fell")).sum())
        if POUR:
            knocked += int((finished & base.termination_manager.get_term("receiver_moved")).sum())

print(f"\ntask {args.task}")
print(f"episodes {done_count}, success {success_count / done_count * 100:.1f} %")
errors = torch.cat(errors) * 1000
if not POUR:
    print(f"distance to goal at the end: median {errors.median().item():.1f} mm, 90 % below {errors.quantile(0.9).item():.1f} mm")
print(f"beaker tipped over: {fell / done_count * 100:.1f} %")
if POUR:
    beads, spilled, speeds = torch.cat(beads), torch.cat(spilled), torch.cat(speeds)
    print(f"poured-into beaker pushed away or tipped over: {knocked / done_count * 100:.1f} %")
    end_tilt, outside = torch.cat(end_tilt), torch.cat(outside)
    print(f"beads in neither beaker at the end: in {(outside > 0).float().mean().item() * 100:.1f} % of the episodes, counts {torch.bincount(outside.long(), minlength=1).tolist()}")
    print(f"beaker tilt at the end: median {end_tilt.median().item():.0f} deg, 90 % below {end_tilt.quantile(0.9).item():.0f} deg")
    off = (beads - pour_mdp.TARGET).abs()
    print(f"poured: median {beads.median().item() * 10:.0f} ml, mean {beads.mean().item() * 10:.0f} ml")
    print(f"poured within 10 ml: {(off <= 1).float().mean().item() * 100:.1f} %, within 20 ml: {(off <= 2).float().mean().item() * 100:.1f} %")
    print(f"poured counts: {torch.bincount(beads.long(), minlength=26).tolist()}")
    print(f"beads next to the beakers in {(spilled > 0).float().mean().item() * 100:.1f} % of the episodes, {spilled.mean().item():.2f} beads on average")
    print(f"top gripper speed per episode: median {speeds.median().item():.2f} m/s, 90 % below {speeds.quantile(0.9).item():.2f} m/s")
if OBSTACLE:
    speeds, clearances = torch.cat(speeds), torch.cat(clearances)
    crossed = clearances[clearances.isfinite()] * 1000
    print(f"placed {placed / done_count * 100:.1f} %, barrier touched in {touches / done_count * 100:.1f} % of the episodes")
    print(f"top gripper speed per episode: median {speeds.median().item():.2f} m/s, 90 % below {speeds.quantile(0.9).item():.2f} m/s")
    tilts = torch.cat(tilts)
    print(f"beaker tilt while carrying: median {tilts.median().item():.0f} deg, 90 % below {tilts.quantile(0.9).item():.0f} deg")
    if len(crossed):
        print(f"beaker over the barrier: median {crossed.median().item():.0f} mm clearance, lowest 10 % under {crossed.quantile(0.1).item():.0f} mm")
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
