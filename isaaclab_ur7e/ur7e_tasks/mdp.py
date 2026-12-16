"""Observation, reward and termination terms for the UR7e beaker tasks.

Everything that needs the tool position uses the TCP = midpoint of the two
finger pads. That way I don't depend on how the flange frame is oriented in
the USD.
"""
import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs.mdp import *  # noqa: F401, F403  (all the standard terms)
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, quat_apply, subtract_frame_transforms

from .robot import FINGER_BODIES, FLANGE_BODY, GRIPPER_JOINT, PAD_OFFSETS

BEAKER_HALF_HEIGHT = 0.0475
GRIPPER_ON_BEAKER = 0.42  # finger_joint angle when the pads touch the 70 mm beaker


# ---------- helpers ----------

def finger_pads_w(robot: Articulation):
    """Centre of both fingertip pads, shape (num_envs, 2, 3)."""
    ids, _ = robot.find_bodies(FINGER_BODIES, preserve_order=True)
    pos, quat = robot.data.body_pos_w[:, ids], robot.data.body_quat_w[:, ids]
    offsets = torch.tensor(PAD_OFFSETS, device=pos.device).expand_as(pos)
    return pos + quat_apply(quat, offsets)


def tcp_pos_w(env, robot_cfg=SceneEntityCfg("robot")):
    return finger_pads_w(env.scene[robot_cfg.name]).mean(dim=1)


def tool_axis_w(env, robot_cfg=SceneEntityCfg("robot")):
    """Unit vector from the flange to the TCP, i.e. where the gripper points."""
    robot: Articulation = env.scene[robot_cfg.name]
    flange_id, _ = robot.find_bodies(FLANGE_BODY)
    axis = tcp_pos_w(env, robot_cfg) - robot.data.body_pos_w[:, flange_id[0], :]
    return axis / axis.norm(dim=-1, keepdim=True).clamp(min=1e-6)


def command_pos_w(env, command_name, robot_cfg=SceneEntityCfg("robot")):
    robot: Articulation = env.scene[robot_cfg.name]
    cmd = env.command_manager.get_command(command_name)[:, :3]
    pos_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, cmd)
    return pos_w


def beaker_height(env, object_cfg=SceneEntityCfg("object")):
    """Height of the beaker bottom above its start height (table top)."""
    obj: RigidObject = env.scene[object_cfg.name]
    return obj.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2] - BEAKER_HALF_HEIGHT


def beaker_upright(env, object_cfg=SceneEntityCfg("object")):
    """cos of the beaker tilt angle (1 = perfectly upright)."""
    obj: RigidObject = env.scene[object_cfg.name]
    z = torch.zeros_like(obj.data.root_pos_w)
    z[:, 2] = 1.0
    return quat_apply(obj.data.root_quat_w, z)[:, 2]


# ---------- observations ----------

def tcp_pos_b(env, robot_cfg=SceneEntityCfg("robot")):
    robot: Articulation = env.scene[robot_cfg.name]
    pos_b, _ = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, tcp_pos_w(env, robot_cfg))
    return pos_b


def object_pos_b(env, robot_cfg=SceneEntityCfg("robot"), object_cfg=SceneEntityCfg("object")):
    robot: Articulation = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    pos_b, _ = subtract_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, obj.data.root_pos_w)
    return pos_b


def gripper_pos(env, robot_cfg=SceneEntityCfg("robot")):
    robot: Articulation = env.scene[robot_cfg.name]
    ids, _ = robot.find_joints(GRIPPER_JOINT)
    return robot.data.joint_pos[:, ids]


# ---------- rewards: reach ----------

def tcp_goal_distance(env, command_name):
    return torch.norm(command_pos_w(env, command_name) - tcp_pos_w(env), dim=-1)


def tcp_goal_distance_tanh(env, command_name, std):
    return 1.0 - torch.tanh(tcp_goal_distance(env, command_name) / std)


def tool_pointing_down(env):
    """1 when the gripper points straight down, 0 when horizontal."""
    return (-tool_axis_w(env)[:, 2]).clamp(min=0.0)


def joint_vel_l2_capped(env, asset_cfg, limit=6.0):
    """joint_vel_l2, but no joint counts as faster than limit (rad/s).

    Pressing into the table sometimes makes the simulation throw one robot around at huge
    speed. Squared, that one robot ruined the value function and the training got worse again.
    """
    robot: Articulation = env.scene[asset_cfg.name]
    return robot.data.joint_vel[:, asset_cfg.joint_ids].clamp(-limit, limit).square().sum(dim=1)


# ---------- rewards: beaker ----------

def tcp_beaker_distance_tanh(env, std, object_cfg=SceneEntityCfg("object")):
    obj: RigidObject = env.scene[object_cfg.name]
    dist = torch.norm(obj.data.root_pos_w - tcp_pos_w(env), dim=-1)
    return 1.0 - torch.tanh(dist / std)


def upright_factor(env):
    """1 when the beaker is upright, 0 from about 37 deg tilt on.

    Scales the lift and carry rewards. Without it the policy wedges the beaker in and
    carries it at 45 deg.
    """
    return ((beaker_upright(env) - 0.8) / 0.2).clamp(0.0, 1.0)


def closing_on_beaker(env, max_distance=0.03, object_cfg=SceneEntityCfg("object")):
    """0 to 1 for closing the gripper, only with the beaker between the fingers.

    Closing takes about 15 policy steps, random open/close actions rarely get there.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    near = torch.norm(obj.data.root_pos_w - tcp_pos_w(env), dim=-1) < max_distance
    return near.float() * upright_factor(env) * (gripper_pos(env)[:, 0] / GRIPPER_ON_BEAKER).clamp(0.0, 1.0)


def pointing_down_at_beaker(env, std=0.1):
    """Gripper vertical while it is at the beaker."""
    return tool_pointing_down(env) * tcp_beaker_distance_tanh(env, std)


def beaker_lifted(env, minimal_height):
    """Grows from 0 on the table to 1 at minimal_height, so the first millimetres already pay."""
    return (beaker_height(env) / minimal_height).clamp(0.0, 1.0) * upright_factor(env)


def beaker_goal_distance_tanh(env, command_name, std, minimal_height, object_cfg=SceneEntityCfg("object")):
    """Only counts once the beaker is off the table, so pushing it there doesn't pay."""
    obj: RigidObject = env.scene[object_cfg.name]
    dist = torch.norm(command_pos_w(env, command_name) - obj.data.root_pos_w, dim=-1)
    return beaker_lifted(env, minimal_height) * (1.0 - torch.tanh(dist / std))


def beaker_tilt_penalty(env):
    """0 when upright, grows with tilt. A real beaker would spill."""
    return 1.0 - beaker_upright(env)


def was_lifted(env, height=0.04):
    """1 once the beaker has been at least 4 cm up in this episode.

    Without this check the policy just slides the beaker over the table to the spot.
    """
    if not hasattr(env, "_beaker_was_lifted"):
        env._beaker_was_lifted = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    env._beaker_was_lifted &= env.episode_length_buf > 1  # new episode
    env._beaker_was_lifted |= beaker_height(env) > height
    return env._beaker_was_lifted.float()


def on_spot_tanh(env, command_name, std=0.05):
    """1 over the spot with the beaker upright, only after it was lifted."""
    return was_lifted(env) * upright_factor(env) * beaker_xy_goal_tanh(env, command_name, std)


def beaker_placed(env, command_name, xy_threshold=0.02, object_cfg=SceneEntityCfg("object")):
    """Beaker was lifted and now stands on the table near the goal spot, upright, and released."""
    obj: RigidObject = env.scene[object_cfg.name]
    xy_err = torch.norm(command_pos_w(env, command_name)[:, :2] - obj.data.root_pos_w[:, :2], dim=-1)
    on_table = beaker_height(env) < 0.01
    upright = beaker_upright(env) > 0.95
    released = gripper_pos(env)[:, 0] < 0.2
    return ((xy_err < xy_threshold) & on_table & upright & released).float() * was_lifted(env)


def beaker_xy_goal_tanh(env, command_name, std, object_cfg=SceneEntityCfg("object")):
    obj: RigidObject = env.scene[object_cfg.name]
    xy_err = torch.norm(command_pos_w(env, command_name)[:, :2] - obj.data.root_pos_w[:, :2], dim=-1)
    return 1.0 - torch.tanh(xy_err / std)


def beaker_lifted_or_on_spot(env, command_name, minimal_height, object_cfg=SceneEntityCfg("object")):
    """Like beaker_lifted, but near the spot the beaker may go down without losing it.

    Otherwise the policy hovers at minimal_height over the spot forever. Flat within 3 cm
    of the spot, so small position errors while going down cost nothing.
    """
    obj: RigidObject = env.scene[object_cfg.name]
    xy_err = torch.norm(command_pos_w(env, command_name)[:, :2] - obj.data.root_pos_w[:, :2], dim=-1)
    over_spot = ((0.06 - xy_err) / 0.03).clamp(0.0, 1.0) * was_lifted(env) * upright_factor(env)
    return torch.maximum(beaker_lifted(env, minimal_height), over_spot)


def beaker_transport(env, command_name, std, minimal_height):
    """Carried towards the spot."""
    lifted = beaker_lifted_or_on_spot(env, command_name, minimal_height)
    return lifted * beaker_xy_goal_tanh(env, command_name, std)


def gripper_action_excess(env, sign, limit=0.2):
    """Keeps the open/close action near its switching point at 0. sign: 1 = open side, -1 = closed side.

    Without it the action settles far on the closed side and the policy never tries to let go.
    """
    return (sign * env.action_manager.action[:, -1] - limit).clamp(min=0.0).square()


def beaker_lowered(env, command_name, std=0.05):
    """Grows while the beaker goes down onto the spot, only pays close to it.

    The 30 cm part starts the descent from any carrying height, the 4 cm part makes the last bit worth it.
    """
    h = beaker_height(env)
    low = 1.0 - 0.3 * (h / 0.3).clamp(0.0, 1.0) - 0.3 * (h / 0.1).clamp(0.0, 1.0) - 0.4 * (h / 0.04).clamp(0.0, 1.0)
    return low * on_spot_tanh(env, command_name, std)


def beaker_released(env, command_name, std=0.05):
    """Opening the gripper with the beaker on the spot, pays a little from 3 cm above the table on.

    Half of it is for the open command itself. Letting go takes several steps in a row, and
    without a reward for the first one the policy keeps holding on.
    """
    on_table = 1.0 - (beaker_height(env) / 0.03).clamp(0.0, 1.0)
    opened = 1.0 - (gripper_pos(env)[:, 0] / GRIPPER_ON_BEAKER).clamp(0.0, 1.0)
    command = (env.action_manager.action[:, -1] >= 0.0).float()  # positive = open
    return on_table * 0.5 * (opened + command) * on_spot_tanh(env, command_name, std)


# ---------- terminations ----------

def beaker_fell(env, max_tilt_cos=0.5):
    """Beaker tipped over (more than 60 deg)."""
    return beaker_upright(env) < max_tilt_cos
