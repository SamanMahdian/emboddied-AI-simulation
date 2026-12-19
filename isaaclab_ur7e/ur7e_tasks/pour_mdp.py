"""Observations, rewards, terminations and the reset for pouring."""
import math

import torch

from isaaclab.utils.math import quat_apply, quat_apply_inverse

from . import mdp
from .cart_scene import BEAKER_500_CFG, BEAKER_500_HEIGHT
from .pour_scene import BEADS, bead_positions

H, R = BEAKER_500_HEIGHT, BEAKER_500_CFG.spawn.radius
TARGET = 10  # beads, 100 ml


# ---------- helpers ----------

def axis_w(env, name="object"):
    """Where the beaker opening points, (0, 0, 1) = upright."""
    quat = env.scene[name].data.root_quat_w
    z = torch.zeros(quat.shape[0], 3, device=quat.device)
    z[:, 2] = 1.0
    return quat_apply(quat, z)


def tool_level(env):
    """1 when the gripper points horizontally. Unlike gripper_level it may turn around its own axis, that is the pouring."""
    z = mdp.tool_axis_w(env)[:, 2]
    return ((1.0 - z.square()).clamp(min=0.0).sqrt() - 0.8).clamp(min=0.0) / 0.2


def pour_side(env):
    """Horizontal direction to the right of the gripper, the side it pours to."""
    t = mdp.tool_axis_w(env)
    side = torch.stack([t[:, 1], -t[:, 0], torch.zeros_like(t[:, 0])], dim=-1)
    return side / side.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def pour_angle(env):
    """0 = upright, positive = tilted to the pouring side (rad)."""
    a = axis_w(env)
    return torch.atan2((a * pour_side(env)).sum(-1), a[:, 2])


def lip_pos_w(env):
    """The point of the rim where the beads run out."""
    a = axis_w(env)
    out = torch.cross(mdp.tool_axis_w(env), a, dim=-1)
    out = out / out.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return env.scene["object"].data.root_pos_w + a * H / 2 + out * R


def lip_distance(env, before=0.03):
    """Horizontal distance from the lip to the pouring point, 3 cm before the middle of the other beaker.

    The beads leave the beaker with some speed and fly a few cm further.
    """
    aim = env.scene["receiver"].data.root_pos_w - before * pour_side(env)
    return (lip_pos_w(env) - aim)[:, :2].norm(dim=-1)


def has_beads(env):
    return "beads" in env.scene.rigid_object_collections


def inside(env, name):
    """Which beads are inside this beaker, (envs, beads)."""
    beaker = env.scene[name].data
    rel = env.scene["beads"].data.object_pos_w - beaker.root_pos_w.unsqueeze(1)
    n = rel.shape[1]
    rel = quat_apply_inverse(beaker.root_quat_w.unsqueeze(1).expand(-1, n, -1).reshape(-1, 4), rel.reshape(-1, 3)).view(-1, n, 3)
    return (rel[..., :2].norm(dim=-1) < R) & (rel[..., 2].abs() < H / 2)


def beads_in(env, name):
    """Share of the beads inside this beaker, 0 to 1."""
    if not has_beads(env):  # first training stage, nothing to pour out
        return torch.full((env.num_envs,), float(name == "object"), device=env.device)
    return inside(env, name).float().mean(dim=1)


def beads_spilled(env):
    """Share of the beads lying on the table, on the balance or on the floor, outside both beakers."""
    if not has_beads(env):
        return torch.zeros(env.num_envs, device=env.device)
    ground = 0.06 if "balance" in env.scene.keys() else 0.02  # a bead next to the beaker on the plate is at 5 cm
    low = env.scene["beads"].data.object_pos_w[..., 2] - env.scene.env_origins[:, 2:3] < ground
    return (low & ~inside(env, "object") & ~inside(env, "receiver")).float().mean(dim=1)


# ---------- observations ----------

def receiver_pos(env):
    return env.scene["receiver"].data.root_pos_w - env.scene["robot"].data.root_pos_w


def lip_to_receiver(env):
    return lip_pos_w(env) - env.scene["receiver"].data.root_pos_w


def fill_levels(env):
    return torch.stack([beads_in(env, "object"), beads_in(env, "receiver")], dim=-1)


def missing(env):
    """Beads still missing (1 = five or more, 0 = done, negative = too many), and the number in the air."""
    flying = (1.0 - beads_in(env, "object") - beads_in(env, "receiver") - beads_spilled(env)).clamp(min=0.0) * BEADS
    return torch.stack([((TARGET - poured(env)) / 5).clamp(-1.0, 1.0), flying / 5], dim=-1)


# ---------- rewards ----------

def over_receiver(env, std=0.04):
    """1 with the lip over the middle of the other beaker."""
    return 1.0 - torch.tanh(lip_distance(env) / std)


def may_tilt(env):
    """0 = the beaker has to be upright, 1 = it is at the other beaker and may tilt."""
    return ((0.12 - lip_distance(env)) / 0.04).clamp(0.0, 1.0)


def posture(env):
    """Upright and level while carrying, only level while pouring."""
    carry = mdp.upright_factor(env) * mdp.gripper_level(env)
    return torch.maximum(carry, may_tilt(env) * tool_level(env))


def holding(env, height):
    """Closed gripper at the grasp point."""
    near = (mdp.grasp_distance(env, height) < 0.03).float()
    return near * posture(env) * (mdp.gripper_pos(env)[:, 0] / mdp.gripper_on_beaker(env)).clamp(0.0, 1.0)


def lifted(env, carry_height, grasp_height=0.07):
    """Only counts with the gripper at the grasp point, otherwise the policy scoops the beaker up."""
    h = env.scene["object"].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2] - H / 2
    grasped = ((0.06 - mdp.grasp_distance(env, grasp_height)) / 0.03).clamp(0.0, 1.0)
    return (h / carry_height).clamp(0.0, 1.0) * posture(env) * grasped


def to_receiver(env, carry_height, max_distance=0.6):
    """Same pay for every centimetre that the lip gets closer to the other beaker."""
    return lifted(env, carry_height) * (1.0 - lip_distance(env) / max_distance).clamp(min=0.0)


def at_receiver(env, carry_height, std=0.04):
    return lifted(env, carry_height) * over_receiver(env, std)


def poured(env):
    """Number of beads in the other beaker."""
    return (beads_in(env, "receiver") * BEADS).round()


def enough(env):
    """Time to stop. One bead before the target, because some are still on the way."""
    return (poured(env) >= TARGET - 1).float()


def amount(env):
    """1 with exactly the target amount in the other beaker, 0 with nothing or twice as much.

    Half of it is a narrow peak, so the last one or two beads matter too.
    """
    off = (poured(env) - TARGET).abs()
    return 0.5 * (1.0 - off / TARGET).clamp(min=0.0) + 0.5 * torch.exp(-((off / 1.5) ** 2))


def poured_right(env, tolerance=1):
    """Success: 100 ml +- 10 ml poured, nothing spilled, beaker upright again and the other one still standing."""
    right = (poured(env) - TARGET).abs() <= tolerance
    upright = (axis_w(env)[:, 2] > 0.9) & (axis_w(env, "receiver")[:, 2] > 0.95)
    return right & upright & (beads_spilled(env) < 0.5 / BEADS)


def tilting(env, carry_height, angle=math.radians(95)):
    """Tilting over the other beaker. Stays paid once enough is poured, so it can turn back."""
    tilt = (pour_angle(env) / angle).clamp(0.0, 1.0)
    return at_receiver(env, carry_height, std=0.08) * torch.maximum(tilt, enough(env))


def back_upright(env, carry_height):
    """After pouring: turn the beaker upright again. Pays less when too much was poured.

    The same for every degree. With the cosine instead, the policy stopped at 76 deg.
    """
    tilt = torch.acos(axis_w(env)[:, 2].clamp(-1.0, 1.0))
    turned = (1.0 - tilt / (math.pi / 2)).clamp(min=0.0)
    return enough(env) * (0.3 + 0.7 * amount(env)) * lifted(env, carry_height) * turned


# ---------- terminations ----------

def source_fell(env):
    """Lying on the table, or dropped."""
    z = env.scene["object"].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return (z < H / 2 + 0.03) & (axis_w(env)[:, 2] < 0.5)


def receiver_moved(env, distance=0.04):
    """The other beaker was pushed away or tipped over."""
    data = env.scene["receiver"].data
    if not hasattr(env, "_receiver_start"):
        env._receiver_start = data.root_pos_w[:, :2].clone()
    return ((data.root_pos_w[:, :2] - env._receiver_start).norm(dim=-1) > distance) | (axis_w(env, "receiver")[:, 2] < 0.9)


# ---------- reset ----------

def reset_beakers(env, env_ids, source, receiver):
    """Both beakers to random places (x range, y range), the beads into the first one."""
    n, dev = len(env_ids), env.device
    origins = env.scene.env_origins[env_ids]

    def place(name, area):
        pose = torch.zeros(n, 7, device=dev)
        for i, (low, high) in enumerate(area):
            pose[:, i] = origins[:, i] + low + (high - low) * torch.rand(n, device=dev)
        pose[:, 2] = origins[:, 2] + H / 2 + 0.001
        pose[:, 3] = 1.0
        env.scene[name].write_root_pose_to_sim(pose, env_ids=env_ids)
        env.scene[name].write_root_velocity_to_sim(torch.zeros(n, 6, device=dev), env_ids=env_ids)
        return pose

    start = place("object", source)
    other = place("receiver", receiver)
    if not hasattr(env, "_receiver_start"):
        env._receiver_start = torch.zeros(env.num_envs, 2, device=dev)
    env._receiver_start[env_ids] = other[:, :2]
    if not has_beads(env):
        return
    local = torch.tensor(bead_positions(), device=dev)
    pose = torch.zeros(n, len(local), 7, device=dev)
    pose[..., :3] = start[:, None, :3] + local
    pose[..., 3] = 1.0
    env.scene["beads"].write_object_link_pose_to_sim(pose, env_ids=env_ids)
    env.scene["beads"].write_object_com_velocity_to_sim(torch.zeros(n, len(local), 6, device=dev), env_ids=env_ids)
