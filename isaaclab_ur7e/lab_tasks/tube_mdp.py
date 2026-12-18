"""Observations, rewards and resets for putting a tube into a rack."""
import torch

from isaaclab.envs.mdp import *  # noqa: F401, F403
from isaaclab.utils.math import quat_apply

from .tube_scene import CAP_RADIUS, COLUMNS, GRASP_HEIGHT, RACK_HEIGHT, ROWS, SEAT, hole_position

CLEAR = RACK_HEIGHT + 0.015  # tube bottom this high above its seat: out of the rack with some room
TOOL = 0.1034  # middle of the fingertips in front of panda_hand
OPEN = 0.04  # position of one finger


# ---------- memory of the episode ----------

def goal_hole(env):
    """Goal hole, env frame."""
    if not hasattr(env, "_goal_hole"):
        env._goal_hole = torch.zeros(env.num_envs, 3, device=env.device)
    return env._goal_hole


def was_lifted(env):
    """The tube has been completely out of the first rack in this episode."""
    if not hasattr(env, "_was_lifted"):
        env._was_lifted = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return env._was_lifted


# ---------- resets ----------

def reset_racks(env, env_ids, shift, slots=True):
    """Racks at random places, the tube in a random hole of the first one, a random hole of the second one is the goal."""
    n = len(env_ids)
    holes = torch.tensor([hole_position(i) for i in range(ROWS * COLUMNS)], device=env.device)
    for name in ["start_rack", "goal_rack"]:
        rack = env.scene[name]
        state = rack.data.default_root_state[env_ids].clone()
        state[:, :2] += (2 * torch.rand(n, 2, device=env.device) - 1) * torch.tensor(shift, device=env.device)
        hole = state[:, :3] + holes[torch.randint(len(holes), (n,), device=env.device)]
        state[:, :3] += env.scene.env_origins[env_ids]
        rack.write_root_pose_to_sim(state[:, :7], env_ids)
        if name == "goal_rack":
            goal_hole(env)[env_ids] = hole
        else:
            tube = env.scene["object"].data.default_root_state[env_ids].clone()
            tube[:, :3] = hole + env.scene.env_origins[env_ids]
            tube[:, 2] += 0.001
            env.scene["object"].write_root_state_to_sim(tube, env_ids)
    was_lifted(env)[env_ids] = False


# ---------- helpers ----------

def tool_w(env):
    robot = env.scene["robot"]
    i = robot.find_bodies("panda_hand")[0][0]
    ahead = torch.zeros(env.num_envs, 3, device=env.device)
    ahead[:, 2] = TOOL
    return robot.data.body_pos_w[:, i] + quat_apply(robot.data.body_quat_w[:, i], ahead)


def tube_axis(env):
    up = torch.zeros(env.num_envs, 3, device=env.device)
    up[:, 2] = 1.0
    return quat_apply(env.scene["object"].data.root_quat_w, up)


def tube(env):
    """Lower end of the tube, env frame."""
    return env.scene["object"].data.root_pos_w - env.scene.env_origins


def cap_w(env):
    return env.scene["object"].data.root_pos_w + GRASP_HEIGHT * tube_axis(env)


def height(env):
    """How far the tube is out of its seat."""
    h = tube(env)[:, 2] - SEAT
    was_lifted(env).logical_or_((h > CLEAR) & (env.episode_length_buf > 1))
    return h


def upright(env):
    """1 upright, 0 from about 26 deg on."""
    return ((tube_axis(env)[:, 2] - 0.9) / 0.1).clamp(0.0, 1.0)


def hole_distance(env):
    return (tube(env) - goal_hole(env))[:, :2].norm(dim=-1)


def finger_opening(env):
    """0 = both fingers on the cap, 1 = open."""
    robot = env.scene["robot"]
    ids = robot.find_joints("panda_finger_joint.*")[0]
    return ((robot.data.joint_pos[:, ids].mean(dim=-1) - CAP_RADIUS) / (OPEN - CAP_RADIUS)).clamp(0.0, 1.0)


def near_cap(env, std):
    return 1.0 - torch.tanh((cap_w(env) - tool_w(env)).norm(dim=-1) / std)


def tube_placed(env):
    """Tube all the way down in the right hole, gripper open, and it was carried there."""
    h = height(env)
    ok = (hole_distance(env) < 0.006) & (h < 0.005) & (tube_axis(env)[:, 2] > 0.95) & (finger_opening(env) > 0.5)
    return ok & was_lifted(env)


def measure(env):
    """Extra numbers for evaluate_lab.py."""
    robot = env.scene["robot"]
    i = robot.find_bodies("panda_hand")[0][0]
    return {
        "speed": robot.data.body_lin_vel_w[:, i].norm(dim=-1),  # the hand doesn't rotate, so the same as the fingertips
        "distance to the middle of the hole (mm)": hole_distance(env) * 1000,
        "tube above its seat (mm)": height(env) * 1000,
    }


# ---------- observations ----------

def tool_pos(env):
    return tool_w(env) - env.scene.env_origins


def tool_velocity(env):
    return env.action_manager.get_term("arm").velocity


def fingers(env):
    return finger_opening(env).unsqueeze(-1)


def cap_from_tool(env):
    return cap_w(env) - tool_w(env)


def hole_from_tube(env):
    return goal_hole(env) - tube(env)


def magnified(env, of, limit=0.03):
    return (of(env) / limit).clamp(-1.0, 1.0)


# ---------- rewards ----------

def closing(env):
    near = (cap_w(env) - tool_w(env)).norm(dim=-1) < 0.012
    return near.float() * (1.0 - finger_opening(env))


def lifted(env):
    """Out of the rack. Over the goal hole (3 mm, full until 6 mm) the tube may go down again without losing this."""
    up = (height(env) / CLEAR).clamp(0.0, 1.0)
    over_hole = ((0.010 - hole_distance(env)) / 0.004).clamp(0.0, 1.0) * was_lifted(env)
    return torch.maximum(up, over_hole) * upright(env)


def too_high(env, free=0.02, limit=0.10):
    """Tube more than 2 cm higher than it has to be to get out of the rack."""
    return ((height(env) - CLEAR - free) / limit).clamp(0.0, 1.0)


def transport(env, max_distance=0.45):
    """The same for every centimetre towards the goal hole."""
    return lifted(env) * was_lifted(env) * (1.0 - hole_distance(env) / max_distance).clamp(min=0.0)


def transport_fine(env, std):
    return lifted(env) * was_lifted(env) * (1.0 - torch.tanh(hole_distance(env) / std))


def inserted(env):
    """Grows on the way down, only within the hole."""
    over_hole = ((0.010 - hole_distance(env)) / 0.004).clamp(0.0, 1.0) * was_lifted(env) * upright(env)
    h = height(env)
    # nothing at the highest point. With a small reward there the policy held the tube exactly over the hole and stayed up
    return over_hole * (1.0 - 0.5 * (h / 0.22).clamp(0.0, 1.0) - 0.5 * (h / CLEAR).clamp(0.0, 1.0))


def released(env):
    """Opening the gripper once the tube is at least 3 cm deep in the hole, half of it for the command itself."""
    deep = (hole_distance(env) < 0.008) & (height(env) < RACK_HEIGHT - 0.030) & was_lifted(env)
    command = (env.action_manager.action[:, -1] >= 0.0).float()
    return deep.float() * 0.5 * (finger_opening(env) + command)


def placed(env):
    return tube_placed(env).float()


def retreat(env):
    """Up and away from the tube after letting go."""
    return tube_placed(env).float() * ((tool_w(env) - cap_w(env))[:, 2] / 0.08).clamp(0.0, 1.0)


def gripper_action_excess(env, limit=1.0):
    return (env.action_manager.action[:, -1].abs() - limit).clamp(min=0.0).square()


def action_size(env):
    """Keeps the arm outputs in the range where they have an effect."""
    return (env.action_manager.action[:, :3].abs() - 1.0).clamp(0.0, 5.0).square().sum(dim=-1)


# ---------- terminations ----------

def tube_lost(env):
    """Tipped over more than 45 deg or next to the racks on the table."""
    return (tube_axis(env)[:, 2] < 0.7) | (tube(env)[:, 2] < -0.02)
