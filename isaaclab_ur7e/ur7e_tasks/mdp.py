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

from .robot import FINGER_PAD_BODIES, FLANGE_BODY, GRIPPER_JOINT

BEAKER_HALF_HEIGHT = 0.0475


# ---------- helpers ----------

def tcp_pos_w(env, robot_cfg=SceneEntityCfg("robot")):
    robot: Articulation = env.scene[robot_cfg.name]
    ids, _ = robot.find_bodies(FINGER_PAD_BODIES, preserve_order=True)
    return robot.data.body_pos_w[:, ids, :].mean(dim=1)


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


# ---------- rewards: beaker ----------

def tcp_beaker_distance_tanh(env, std, object_cfg=SceneEntityCfg("object")):
    obj: RigidObject = env.scene[object_cfg.name]
    dist = torch.norm(obj.data.root_pos_w - tcp_pos_w(env), dim=-1)
    return 1.0 - torch.tanh(dist / std)


def beaker_lifted(env, minimal_height):
    return (beaker_height(env) > minimal_height).float()


def beaker_goal_distance_tanh(env, command_name, std, minimal_height, object_cfg=SceneEntityCfg("object")):
    """Only counts once the beaker is off the table, so pushing it there doesn't pay."""
    obj: RigidObject = env.scene[object_cfg.name]
    dist = torch.norm(command_pos_w(env, command_name) - obj.data.root_pos_w, dim=-1)
    return (beaker_height(env) > minimal_height).float() * (1.0 - torch.tanh(dist / std))


def beaker_tilt_penalty(env):
    """0 when upright, grows with tilt. A real beaker would spill."""
    return 1.0 - beaker_upright(env)


def beaker_placed(env, command_name, xy_threshold=0.02, object_cfg=SceneEntityCfg("object")):
    """Beaker standing on the table near the goal spot, upright, and released."""
    obj: RigidObject = env.scene[object_cfg.name]
    xy_err = torch.norm(command_pos_w(env, command_name)[:, :2] - obj.data.root_pos_w[:, :2], dim=-1)
    on_table = beaker_height(env) < 0.01
    upright = beaker_upright(env) > 0.95
    released = gripper_pos(env)[:, 0] < 0.2
    return ((xy_err < xy_threshold) & on_table & upright & released).float()


def beaker_xy_goal_distance_tanh(env, command_name, std, object_cfg=SceneEntityCfg("object")):
    obj: RigidObject = env.scene[object_cfg.name]
    xy_err = torch.norm(command_pos_w(env, command_name)[:, :2] - obj.data.root_pos_w[:, :2], dim=-1)
    return 1.0 - torch.tanh(xy_err / std)


# ---------- terminations ----------

def beaker_fell(env, max_tilt_cos=0.5):
    """Beaker tipped over (more than 60 deg)."""
    return beaker_upright(env) < max_tilt_cos


def beaker_placed_done(env, command_name):
    return beaker_placed(env, command_name).bool()
