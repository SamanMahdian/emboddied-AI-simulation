"""Rules for the handover: the right action for every situation, used as teacher in teach_lab.py.

The rules only use things the policy also sees, so it can learn them.
"""
import torch

from isaaclab.utils.math import quat_apply

from . import handover_mdp as mdp
from .handover_scene import ORIENTATION, START

GAIN = 25.0  # full speed until 4 cm before the goal


def _approach(env, side, distance):
    """Way of the tool to a point in front of the grasp. The less it is in line with the tube, the further away it stays."""
    back = quat_apply(torch.tensor(ORIENTATION[side], device=env.device).repeat(env.num_envs, 1),
                      torch.tensor([0.0, 0.0, -1.0], device=env.device).repeat(env.num_envs, 1))
    way = mdp.grasp_from_tool(env, side)
    if distance is not None:
        return way + distance * back
    sideways = (way - (way * back).sum(-1, keepdim=True) * back).norm(dim=-1, keepdim=True)
    return way + (4.0 * (sideways - 0.004)).clamp(0.0, 0.07) * back


def teacher(env):
    pick = lambda condition, a, b: torch.where(condition.unsqueeze(-1), a, b)  # noqa: E731
    home = {s: torch.tensor(START[s], device=env.device) - mdp.tool(env, s) for s in ["left", "right"]}
    up = torch.tensor([0.0, 0.0, 1.0], device=env.device)
    zero = torch.zeros(env.num_envs, 3, device=env.device)
    lifted, handed = mdp.was_lifted(env), mdp.handed_over(env)
    hold = {s: mdp.holds(env, s) for s in ["left", "right"]}
    way = {s: mdp.grasp_from_tool(env, s).norm(dim=-1) for s in ["left", "right"]}
    height, to_hole = mdp.height(env), mdp.hole_from_tube(env)
    meeting = mdp.meet_from_tube(env)
    rise = (mdp.CLEAR + 0.015 - height).unsqueeze(-1) * up

    # before the handover
    giving = hold["right"] & lifted
    left = pick(hold["left"], pick(lifted, meeting, rise), pick(way["left"] < 0.006, zero, _approach(env, "left", None)))
    left = pick(giving, zero, left)
    left_closed = ((way["left"] < 0.006) | hold["left"]) & ~giving
    there = lifted & (meeting.norm(dim=-1) < 0.015)
    right = pick(there, pick((way["right"] < 0.006) | hold["right"], zero, _approach(env, "right", None)), home["right"])
    right_closed = there & ((way["right"] < 0.006) | hold["right"])

    # after it
    free = way["left"] > 0.07
    left = pick(handed, pick(free, home["left"], _approach(env, "left", 0.10)), left)
    left_closed &= ~handed
    over = to_hole[:, :2].norm(dim=-1)
    seated = (over < 0.008) & (height < 0.004)
    carry = to_hole * (1.0 - up) + rise
    carry = pick((over < 0.0015) | ((over < 0.004) & (height < mdp.CLEAR)), to_hole, carry)
    away = pick(mdp.opening(env, "right") > 0.5, _approach(env, "right", 0.10), zero)
    right = pick(handed, pick(seated, away, carry), right)
    right_closed = torch.where(handed, ~seated, right_closed)

    grip = torch.stack([left_closed, right_closed], dim=-1)
    return torch.cat([(left * GAIN).clamp(-1, 1), (right * GAIN).clamp(-1, 1), torch.where(grip, -0.5, 0.5)], dim=-1)
