"""Commands, observations, rewards, terminations and resets for pouring onto the balance."""
import os

import torch

from isaaclab.envs.mdp import UniformPoseCommand, UniformPoseCommandCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from . import balance, mdp
from .cart_scene import BEAKER_500_HEIGHT, ORBBEC_LENS
from .cart_scene import _f as CAMERA_AXIS
from .cart_scene import _out as CAMERA_UP
from .pour_mdp import axis_w, bead_positions, has_beads
from .robot import ARM_JOINTS, FLANGE_BODY

H = BEAKER_500_HEIGHT
ON_TABLE = H / 2 + 0.001


# ---------- target: the middle of the weighing plate ----------

class PlateCommand(UniformPoseCommand):
    """Where the beaker has to stand: on the plate, also when the balance gets pushed."""

    def _resample_command(self, env_ids):
        self._follow()

    def _update_command(self):
        self._follow()

    def _follow(self):
        self.pose_command_b[:, :3] = balance.point_w(self._env, balance.PLATE) - self._env.scene["robot"].data.root_pos_w
        self.pose_command_b[:, 2] = balance.HEIGHT + H / 2
        self.pose_command_b[:, 3], self.pose_command_b[:, 4:] = 1.0, 0.0


@configclass
class PlateCommandCfg(UniformPoseCommandCfg):
    class_type: type = PlateCommand


# ---------- reset ----------

def _write(env, env_ids, name, pos, yaw=None, quat=None):
    n = len(env_ids)
    pose = torch.zeros(n, 7, device=env.device)
    pose[:, :3] = pos + env.scene.env_origins[env_ids]
    if quat is not None:
        pose[:, 3:] = quat
    else:
        yaw = torch.zeros(n, device=env.device) if yaw is None else yaw
        pose[:, 3], pose[:, 6] = torch.cos(yaw / 2), torch.sin(yaw / 2)
    env.scene[name].write_root_pose_to_sim(pose, env_ids=env_ids)
    env.scene[name].write_root_velocity_to_sim(torch.zeros(n, 6, device=env.device), env_ids=env_ids)
    return pose


def remember(env, env_ids, names):
    """Start positions, to see later what was pushed away."""
    if not hasattr(env, "_start"):
        env._start = {}
    for name in names:
        store = env._start.setdefault(name, torch.zeros(env.num_envs, 3, device=env.device))
        store[env_ids] = env.scene[name].data.root_pos_w[env_ids]


def fill(env, env_ids, name, beads="beads"):
    """All beads into this beaker."""
    local = torch.tensor(bead_positions(), device=env.device)
    pose = torch.zeros(len(env_ids), len(local), 7, device=env.device)
    pose[..., :3] = env.scene[name].data.root_pos_w[env_ids][:, None] + local
    pose[..., 3] = 1.0
    env.scene[beads].write_object_link_pose_to_sim(pose, env_ids=env_ids)
    env.scene[beads].write_object_com_velocity_to_sim(torch.zeros(len(env_ids), len(local), 6, device=env.device), env_ids=env_ids)


def reset_beads(env, env_ids, name):
    fill(env, env_ids, name)


def reset_table(env, env_ids, places, yaw=0.15, filled=None, home=None, joint_noise=0.02):
    """Everything to a random place. places: name -> (x range, y range), the balance is also turned by up to +-yaw (rad).

    home: arm joints at the start (rad), +-joint_noise.
    """
    n = len(env_ids)
    if home is not None:
        robot = env.scene["robot"]
        q = robot.data.default_joint_pos[env_ids].clone()
        arm = robot.find_joints(ARM_JOINTS, preserve_order=True)[0]
        q[:, arm] = q.new_tensor(home) + joint_noise * (2 * torch.rand(n, len(arm), device=env.device) - 1)
        robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=env_ids)
        robot.set_joint_position_target(q, env_ids=env_ids)
    for name, area in places.items():
        pos = torch.zeros(n, 3, device=env.device)
        for i, (low, high) in enumerate(area):
            pos[:, i] = low + (high - low) * torch.rand(n, device=env.device)
        pos[:, 2] = 0.001 if name == "balance" else ON_TABLE
        _write(env, env_ids, name, pos, (2 * torch.rand(n, device=env.device) - 1) * yaw if name == "balance" else None)
    if filled and has_beads(env):
        fill(env, env_ids, filled)
    remember(env, env_ids, places)


def stand_on_balance(env, env_ids, name, spread=0.01):
    """Puts this beaker on the plate, up to 1 cm beside the middle."""
    pos = (balance.point_w(env, balance.PLATE) - env.scene.env_origins)[env_ids]
    pos[:, :2] += (2 * torch.rand(len(env_ids), 2, device=env.device) - 1) * spread
    pos[:, 2] += H / 2 + 0.001
    _write(env, env_ids, name, pos)
    remember(env, env_ids, [name])


def save_states(env, env_ids, names):
    """What reset_from_states needs, positions relative to the robot."""
    out = {"joints": env.scene["robot"].data.joint_pos[env_ids].clone()}
    for name in names:
        data = env.scene[name].data
        out[name] = torch.cat([data.root_pos_w[env_ids] - env.scene.env_origins[env_ids], data.root_quat_w[env_ids]], dim=-1)
    if has_beads(env):
        data = env.scene["beads"].data
        out["beads"] = torch.cat([data.object_pos_w[env_ids] - env.scene.env_origins[env_ids][:, None], data.object_quat_w[env_ids]], dim=-1)
    return out


def reset_from_states(env, env_ids, files, names, joint_noise=0.02, filled=None, joint_speed=0.0):
    """Starts where the skill before ended. names: name in this scene -> name in the file, one dict or one per file.

    joint_speed: the arm still moves a bit when the next skill takes over, random up to this speed (rad/s).
    """
    if not hasattr(env, "_banks"):
        here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "logs")
        env._banks = [torch.load(os.path.join(here, f), map_location=env.device) for f in files]
    which = torch.randint(len(env._banks), (len(env_ids),), device=env.device)
    robot = env.scene["robot"]
    for b, bank in enumerate(env._banks):
        ids = env_ids[which == b]
        if len(ids) == 0:
            continue
        pick = torch.randint(len(bank["joints"]), (len(ids),), device=env.device)
        q = bank["joints"][pick].clone()
        arm = robot.find_joints(ARM_JOINTS)[0]
        q[:, arm] += (2 * torch.rand(len(ids), len(arm), device=env.device) - 1) * joint_noise
        speed = torch.zeros_like(q)
        speed[:, arm] = (2 * torch.rand(len(ids), len(arm), device=env.device) - 1) * joint_speed
        robot.write_joint_state_to_sim(q, speed, env_ids=ids)
        robot.set_joint_position_target(q, env_ids=ids)
        mine = names[b] if isinstance(names, (list, tuple)) else names
        for name, source in mine.items():
            _write(env, ids, name, bank[source][pick, :3], quat=bank[source][pick, 3:])
        if filled and has_beads(env):
            fill(env, ids, filled)
        elif has_beads(env) and "beads" in bank:
            pose = bank["beads"][pick].clone()
            pose[..., :3] += env.scene.env_origins[ids][:, None]
            env.scene["beads"].write_object_link_pose_to_sim(pose, env_ids=ids)
            env.scene["beads"].write_object_com_velocity_to_sim(torch.zeros(len(ids), pose.shape[1], 6, device=env.device), env_ids=ids)
    remember(env, env_ids, names[0] if isinstance(names, (list, tuple)) else names)


# ---------- terminations ----------

def pushed(env, name, distance):
    """This object was pushed away, lifted or tipped over, in m from where it stood at the start."""
    data = env.scene[name].data
    if not hasattr(env, "_start"):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return ((data.root_pos_w - env._start[name]).norm(dim=-1) > distance) | (axis_w(env, name)[:, 2] < 0.95)


def push_distance(env, name):
    if not hasattr(env, "_start"):
        return torch.zeros(env.num_envs, device=env.device)
    return (env.scene[name].data.root_pos_w - env._start[name]).norm(dim=-1).clamp(max=0.05)


# ---------- putting down and letting go ----------

def too_low(env, command_name, margin=0.025, near=0.17):
    """1 when the beaker is down at the height of the plate but not over its middle yet, 0 from 2.5 cm above the plate on.

    On the table it doesn't matter if the beaker slides the last centimetres. Here it pushed the balance away.
    """
    xy_err = (mdp.command_pos_w(env, command_name) - env.scene["object"].data.root_pos_w)[:, :2].norm(dim=-1)
    low = 1.0 - ((mdp.beaker_height(env) - balance.HEIGHT) / margin).clamp(0.0, 1.0)
    beside = ((xy_err - 0.012) / 0.02).clamp(0.0, 1.0) * (xy_err < near)
    return low * beside


def still_holding(env, command_name):
    """The gripper action is not clearly open (0.3) although the beaker stands on its spot.

    The reward for letting go only starts when the action crosses 0. At -0.4 the policy never found that out by trying.
    This one already shows the direction. With 0 instead of 0.3 the gripper kept opening and closing and dragged the beaker along.
    """
    on_table = 1.0 - (mdp.beaker_height(env) / 0.01).clamp(0.0, 1.0)
    closed = (0.3 - env.action_manager.action[:, -1]).clamp(0.0, 1.0)
    return on_table * closed * mdp.on_spot_tanh(env, command_name, 0.05)


def open_in_air(env, height=0.03):
    """Ends the episode: the gripper gets the command to open (action above 0) while the beaker hangs in the air.

    In the very first steps the action was a bit above 0, so the gripper opened for a moment and the beaker slipped. A penalty alone
    didn't help, two steps of 350 count too little. Ending the episode makes exactly these steps expensive, and it practices them more often.
    """
    return (mdp.beaker_height(env) > height) & (env.action_manager.action[:, -1] > 0.0) & (env.episode_length_buf > 0)


def loose_in_air(env, height=0.03):
    """Shows the direction for open_in_air: the gripper action is not clearly closed (-0.5) while the beaker hangs in the air."""
    return (mdp.beaker_height(env) > height) * (env.action_manager.action[:, -1] + 0.5).clamp(0.0, 1.0)


def low_beside(env, name="receiver", near=0.14, margin=0.06):
    """Grows from 0 to 1 when the held beaker sinks below the rim of the other one (2 cm reserve) while it is still next to it.

    After pouring, the beaker hangs 4 cm above that rim and 6 cm beside the middle. The old policy carries lower than that and hit it.
    """
    held, other = env.scene["object"].data.root_pos_w, env.scene[name].data.root_pos_w
    gap = held[:, 2] - other[:, 2] - 0.12  # bottom of the one above the rim of the other
    close = ((near - (held - other)[:, :2].norm(dim=-1)) / 0.03).clamp(0.0, 1.0)
    return ((0.02 - gap) / margin).clamp(0.0, 1.0) * close


CLEAR = 0.15  # m, how far the gripper moves back after letting go


def retreated(env, command_name, support=0.0):
    """After the beaker was put down: grows until the open gripper is 15 cm away from it."""
    away = (mdp.grasp_distance(env, 0.07) / CLEAR).clamp(0.0, 1.0)
    return mdp.beaker_placed(env, command_name, support=support) * away


# ---------- pouring ----------

def pitched(env):
    """The beaker leans forward or back in the gripper, or the gripper points up or down while it holds the beaker in the air.

    Then the beads leave over the side of the rim that points to the robot and land 7 cm beside the other beaker.
    """
    tool = mdp.tool_axis_w(env)
    lean = (tool * axis_w(env)).sum(-1)
    return (tool[:, 2].square() + lean.square()) * (mdp.beaker_height(env) > 0.05)


# ---------- looking at the display ----------

LOOK_DISTANCE = 0.24  # m from the lens to the display


def display_pos(env):
    """Middle of the display and the direction of its text, from the robot."""
    pos = balance.point_w(env, balance.SCREEN) - env.scene["robot"].data.root_pos_w
    return torch.cat([pos, balance.direction_w(env, balance.TEXT)[:, :2]], dim=-1)


def camera_frame(env):
    """Lens position, viewing direction to the display and up direction of the wrist camera."""
    robot = env.scene["robot"]
    flange = robot.find_bodies(FLANGE_BODY)[0][0]
    pos, quat = robot.data.body_link_pos_w[:, flange], robot.data.body_link_quat_w[:, flange]
    turn = lambda v: quat_apply(quat, quat.new_tensor(v).expand(len(quat), 3))  # noqa: E731
    up = turn(CAMERA_UP)
    ray = turn(CAMERA_AXIS) + 0.25 * up  # a bit above the middle of the picture, the fingers are in the lower part
    return pos + turn(ORBBEC_LENS), ray / ray.norm(dim=-1, keepdim=True), up


def view_goal(env):
    """Where the lens should be and where it should look: from the side of the robot, so the beaker is behind the display."""
    up = balance.direction_w(env, balance.UP)
    look = 0.55 * up - balance.direction_w(env, balance.NORMAL)
    look = look / look.norm(dim=-1, keepdim=True)
    return balance.point_w(env, balance.SCREEN) - LOOK_DISTANCE * look, look, up


def view_error(env):
    """Lens position error (m) and rotation error (rad)."""
    pos, ray, up = camera_frame(env)
    goal, look, goal_up = view_goal(env)
    turn = 1.0 - (ray * look).sum(-1)
    side = torch.cross(ray, up, dim=-1)
    goal_side = torch.cross(look, goal_up, dim=-1)
    roll = 1.0 - (side * goal_side).sum(-1) / (side.norm(dim=-1) * goal_side.norm(dim=-1))
    return (pos - goal).norm(dim=-1), torch.sqrt(2 * torch.maximum(turn, roll).clamp(min=0.0) + 1e-9)


def view_position(env, std):
    return 1.0 - torch.tanh(view_error(env)[0] / std)


def view_turned(env, near=0.2):
    """Same pay for every degree. The tanh version is flat far away, and the camera stayed turned the wrong way."""
    pos, rot = view_error(env)
    return (1.0 - rot / 2.0).clamp(min=0.0) * (1.0 - torch.tanh(pos / near))


def view_rotation(env, std, near=0.2):
    """Rotation, counts more and more the closer the camera is."""
    pos, rot = view_error(env)
    return (1.0 - torch.tanh(rot / std)) * (1.0 - torch.tanh(pos / near))


def sees_display(env, max_pos=0.04, max_rot=0.15):
    """Success: lens within 4 cm and 9 deg of the goal, and nearly standing still."""
    pos, rot = view_error(env)
    return (pos < max_pos) & (rot < max_rot) & (mdp.tcp_speed(env) < 0.06)


# ---------- back to the start pose of the pouring ----------

def start_pose_error(env):
    """Largest difference of an arm joint to the default pose, rad."""
    robot = env.scene["robot"]
    arm = robot.find_joints(ARM_JOINTS, preserve_order=True)[0]
    return (robot.data.joint_pos - robot.data.default_joint_pos)[:, arm].abs().amax(dim=1)


def near_start_pose(env, std):
    return 1.0 - torch.tanh(start_pose_error(env) / std)


def at_start_pose(env, limit=0.06):
    return (start_pose_error(env) < limit) & (mdp.tcp_speed(env) < 0.06)


def at_start_pose_bonus(env):
    return at_start_pose(env).float()


def sees_display_bonus(env):
    return sees_display(env).float()
