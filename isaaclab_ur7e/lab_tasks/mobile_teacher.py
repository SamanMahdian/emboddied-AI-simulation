"""Rules for the mobile robot: the right action for every situation, used as teacher in teach_lab.py.

Drive to the tube, take it, lift it, drive to the goal bench, put it into the hole, let go. The base only drives while the
gripper is up, and the rules start from wherever the robot is, so the teacher can also correct the mistakes of the policy.
"""
import torch

from . import mobile_mdp as mdp
from .mobile_env_cfg import START
from .mobile_scene import BENCH

ARM_GAIN = 20.0  # full speed until 5 cm before the goal
CARRY = mdp.CLEAR + 0.02  # tube bottom above its seat while carrying


def drive(env, error):
    """Speed command for the base: full speed, then brake in time and slow down in the last cm."""
    cfg = env.action_manager.get_term("base").cfg
    speed = torch.minimum((2 * cfg.max_accel * error.abs()).sqrt() * 0.8, error.abs() * 4.0).clamp(max=cfg.max_speed)
    return torch.sign(error) * speed / cfg.max_speed


def teacher(env):
    pick = lambda condition, a, b: torch.where(condition.unsqueeze(-1), a, b)  # noqa: E731
    up = torch.tensor([0.0, 0.0, 1.0], device=env.device)
    base = mdp.base_pos(env)
    to_cap, to_hole = mdp.cap_from_tool(env), mdp.hole_from_tube(env)
    height, opening = mdp.height(env), mdp.finger_opening(env)
    tool_local = mdp.tool_pos(env) - torch.cat([base, torch.full_like(base[:, :1], -BENCH)], dim=-1)
    holding = (to_cap.norm(dim=-1) < 0.012) & (opening < 0.35)
    carrying = holding & mdp.was_lifted(env)
    seated = (to_hole[:, :2].norm(dim=-1) < 0.008) & (height < 0.004) & mdp.was_lifted(env)

    # base: under the tube, or under the goal hole once the tube is out of its rack
    area = env.action_manager.get_term("base").cfg.area
    goal_y = torch.where(carrying, mdp.goal_hole(env)[:, 1], mdp.tube(env)[:, 1]).clamp(area[0][1] + 0.01, area[1][1] - 0.01)
    error = torch.stack([-base[:, 0], goal_y - base[:, 1]], dim=-1)
    there = error.abs().amax(dim=-1) < 0.02
    up_high = (tool_local[:, 2] > BENCH + 0.20) | (carrying & (height > mdp.CLEAR))
    may_drive = ~there & ~seated & up_high
    base_action = pick(may_drive, drive(env, error), torch.zeros_like(error))

    # arm
    home = torch.tensor(START, device=env.device) - tool_local
    side = to_cap[:, :2].norm(dim=-1)
    grasp = pick(side > 0.004, to_cap + 0.06 * up, to_cap)
    lift = (CARRY - height).unsqueeze(-1) * up
    hold = torch.cat([home[:, :2], lift[:, 2:]], dim=-1)
    over = to_hole[:, :2].norm(dim=-1)
    carry = to_hole * (1.0 - up) + lift
    place = pick((over < 0.0015) | ((over < 0.004) & (height < mdp.CLEAR)), to_hole, carry)
    away = pick(opening > 0.5, to_cap + 0.10 * up, torch.zeros_like(to_cap))

    arm = pick(there, grasp, home)  # not holding the tube
    arm = pick(holding & ~mdp.was_lifted(env), lift, arm)
    arm = pick(carrying, pick(there, place, hold), arm)
    arm = pick(seated, away, arm)
    close = ((to_cap.norm(dim=-1) < 0.006) | holding) & ~seated

    return torch.cat([base_action, (arm * ARM_GAIN).clamp(-1, 1), torch.where(close, -1.0, 1.0).unsqueeze(-1)], dim=-1)
