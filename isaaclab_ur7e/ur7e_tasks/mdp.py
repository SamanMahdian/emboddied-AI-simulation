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

GRIPPER_ON_BEAKER = 0.42  # finger_joint angle when the pads touch the 70 mm beaker
PAD_GAP_OPEN = 0.1444  # m between the pads with the gripper open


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


def gripper_on_beaker(env, object_cfg=SceneEntityCfg("object")):
    """finger_joint angle when the pads touch the beaker of this task (0.42 for 70 mm, linear in the gap)."""
    diameter = 2 * env.scene[object_cfg.name].cfg.spawn.radius
    return GRIPPER_ON_BEAKER * (PAD_GAP_OPEN - diameter) / (PAD_GAP_OPEN - 0.07)


def beaker_height(env, object_cfg=SceneEntityCfg("object")):
    """Height of the beaker bottom above its start height (table top)."""
    obj: RigidObject = env.scene[object_cfg.name]
    return obj.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2] - obj.cfg.spawn.height / 2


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
    return near.float() * upright_factor(env) * (gripper_pos(env)[:, 0] / gripper_on_beaker(env)).clamp(0.0, 1.0)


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


def beaker_placed(env, command_name, xy_threshold=0.02, object_cfg=SceneEntityCfg("object"), support=0.0):
    """Beaker was lifted and now stands near the goal spot, upright, and released. support: height it stands on, 0 = table."""
    obj: RigidObject = env.scene[object_cfg.name]
    xy_err = torch.norm(command_pos_w(env, command_name)[:, :2] - obj.data.root_pos_w[:, :2], dim=-1)
    on_table = (beaker_height(env) - support).abs() < 0.01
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


def beaker_lowered(env, command_name, std=0.05, support=0.0):
    """Grows while the beaker goes down onto the spot, only pays close to it.

    The 30 cm part starts the descent from any carrying height, the 4 cm part makes the last bit worth it.
    """
    h = beaker_height(env) - support
    low = 1.0 - 0.3 * (h / 0.3).clamp(0.0, 1.0) - 0.3 * (h / 0.1).clamp(0.0, 1.0) - 0.4 * (h / 0.04).clamp(0.0, 1.0)
    return low * on_spot_tanh(env, command_name, std)


def beaker_released(env, command_name, std=0.05, support=0.0):
    """Opening the gripper with the beaker on the spot, pays a little from 3 cm above the table on.

    Half of it is for the open command itself. Letting go takes several steps in a row, and
    without a reward for the first one the policy keeps holding on.
    """
    on_table = 1.0 - ((beaker_height(env) - support) / 0.03).clamp(0.0, 1.0)
    opened = 1.0 - (gripper_pos(env)[:, 0] / gripper_on_beaker(env)).clamp(0.0, 1.0)
    command = (env.action_manager.action[:, -1] >= 0.0).float()  # positive = open
    return on_table * 0.5 * (opened + command) * on_spot_tanh(env, command_name, std)


# ---------- rewards: grasp from the side ----------

def gripper_level(env, robot_cfg=SceneEntityCfg("robot")):
    """1 when the gripper lies horizontal with both fingers at the same height, 0 from about 37 deg on."""
    pads = finger_pads_w(env.scene[robot_cfg.name])
    fingers = pads[:, 0] - pads[:, 1]
    slope = torch.maximum(tool_axis_w(env, robot_cfg)[:, 2].abs(), (fingers[:, 2] / fingers.norm(dim=-1).clamp(min=1e-6)).abs())
    return ((1.0 - slope.square()).clamp(min=0.0).sqrt() - 0.8).clamp(min=0.0) / 0.2


def grasp_distance(env, height, object_cfg=SceneEntityCfg("object")):
    """TCP to the grasp point: on the beaker axis, height above the bottom."""
    obj: RigidObject = env.scene[object_cfg.name]
    up = torch.zeros_like(obj.data.root_pos_w)
    up[:, 2] = height - obj.cfg.spawn.height / 2
    return (obj.data.root_pos_w + quat_apply(obj.data.root_quat_w, up) - tcp_pos_w(env)).norm(dim=-1)


def side_reaching(env, std, height):
    """Close to the grasp point. Half of it only with a level gripper."""
    return (1.0 - torch.tanh(grasp_distance(env, height) / std)) * 0.5 * (1.0 + gripper_level(env))


def side_closing(env, height, max_distance=0.03):
    """closing_on_beaker for the grasp from the side."""
    near = (grasp_distance(env, height) < max_distance).float()
    closed = (gripper_pos(env)[:, 0] / gripper_on_beaker(env)).clamp(0.0, 1.0)
    return near * upright_factor(env) * gripper_level(env) * closed


def side_lifted(env, command_name, minimal_height):
    return beaker_lifted_or_on_spot(env, command_name, minimal_height) * gripper_level(env)


def side_transport(env, command_name, std, minimal_height):
    return side_lifted(env, command_name, minimal_height) * beaker_xy_goal_tanh(env, command_name, std)


def side_transport_linear(env, command_name, minimal_height, max_distance=0.6):
    """Pays the same for every centimetre towards the spot.

    The tanh version is almost flat 50 cm away. The slow arm then just held the beaker up and never moved it.
    """
    xy_err = torch.norm(command_pos_w(env, command_name)[:, :2] - env.scene["object"].data.root_pos_w[:, :2], dim=-1)
    return side_lifted(env, command_name, minimal_height) * (1.0 - xy_err / max_distance).clamp(min=0.0)


# ---------- rewards: barrier and speed limit ----------

def barrier_contact(env, threshold=1.0, sensor_name="barrier_contact"):
    """1 while the robot or the beaker touches the barrier with more than 1 N."""
    forces = env.scene[sensor_name].data.net_forces_w_history  # (envs, history, 1, 3)
    return (forces.norm(dim=-1).amax(dim=(1, 2)) > threshold).float()


def tcp_speed(env, robot_cfg=SceneEntityCfg("robot")):
    """Speed of the point between the fingertips, m/s."""
    robot: Articulation = env.scene[robot_cfg.name]
    flange_id = robot.find_bodies(FLANGE_BODY)[0][0]
    arm = tcp_pos_w(env, robot_cfg) - robot.data.body_link_pos_w[:, flange_id]
    vel = robot.data.body_link_lin_vel_w[:, flange_id] + torch.cross(robot.data.body_link_ang_vel_w[:, flange_id], arm, dim=-1)
    return vel.norm(dim=-1)


def tcp_speed_excess(env, limit):
    return (tcp_speed(env) - limit).clamp(0.0, 2.0)


def _progress(env, start, end):
    return min(max((env.common_step_counter - start) / (end - start), 0.0), 1.0)


def raise_barrier(env, env_ids, height, start, end, asset_name="barrier"):
    """Curriculum: the barrier comes out of the table slowly. Each env gets the new height at its next reset."""
    barrier: RigidObject = env.scene[asset_name]
    visible = height * _progress(env, start, end)
    hidden = 0.005 if visible == 0.0 else 0.0  # really under the table surface at first
    barrier.data.default_root_state[:, 2] = visible - height / 2 + 0.001 - hidden
    return visible


def lower_joint_speed_limit(env, env_ids, fast, slow, start, end, asset_cfg):
    """Curriculum: joint speed limit from fast to slow (rad/s)."""
    limit = fast + (slow - fast) * _progress(env, start, end)
    if abs(getattr(env, "_joint_speed_limit", 0.0) - limit) > 0.01 or limit == slow != getattr(env, "_joint_speed_limit", 0.0):
        env.scene[asset_cfg.name].write_joint_velocity_limit_to_sim(limit, joint_ids=asset_cfg.joint_ids)
        env._joint_speed_limit = limit
    return limit


def ramp_reward_weight(env, env_ids, term_name, first, last, start, end):
    """Curriculum: changes a reward weight slowly instead of in one jump."""
    weight = first + (last - first) * _progress(env, start, end)
    term = env.reward_manager.get_term_cfg(term_name)
    term.weight = weight
    env.reward_manager.set_term_cfg(term_name, term)
    return weight


# ---------- terminations ----------

def beaker_fell(env, max_tilt_cos=0.5):
    """Beaker tipped over (more than 60 deg)."""
    return beaker_upright(env) < max_tilt_cos


def barrier_hit(env):
    """Robot or beaker touches the barrier."""
    return barrier_contact(env) > 0
