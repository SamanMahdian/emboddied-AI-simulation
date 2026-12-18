"""Observations and rewards for handing a tube from the left to the right arm and putting it into a rack.

The left arm holds the cap, the right arm takes the tube below it.
"""
import torch

from isaaclab.utils.math import quat_apply

from .handover_scene import START, TOOL
from .tube_mdp import (  # noqa: F401
    CLEAR, GRASP_HEIGHT, RACK_HEIGHT, BinaryJointPositionActionCfg, goal_hole, height, hole_distance,
    action_rate_l2, hole_from_tube, inserted, last_action, lifted, modify_reward_weight, reset_racks, reset_scene_to_default, time_out, tube, tube_axis,
    tube_lost, upright, was_lifted,
)
from .tube_scene import CAP_RADIUS, TUBE_RADIUS

OPEN = {"left": 0.018, "right": 0.044}  # finger opening. Wider, the left fingers touch the right hand when they let go
MEET = (0.40, 0.0, 0.150)  # lower end of the tube at the handover, env frame
BODY_HEIGHT = 0.070  # grasp of the right hand, from the lower end of the tube
RADIUS = {"left": CAP_RADIUS, "right": TUBE_RADIUS}
GRASP = {"left": GRASP_HEIGHT, "right": BODY_HEIGHT}


# ---------- resets ----------

def _handed_flag(env):
    if not hasattr(env, "_handed_over"):
        env._handed_over = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return env._handed_over


def save_state(env):
    """Everything needed to start an episode from here, see reset_handover."""
    robot, origin = env.scene["robot"], env.scene.env_origins
    state = {"joints": robot.data.joint_pos.clone(), "hole": goal_hole(env).clone(), "lifted": was_lifted(env).clone(), "handed": handed_over(env).clone()}
    for name in ["object", "start_rack", "goal_rack"]:
        state[name] = env.scene[name].data.root_state_w[:, :7].clone()
        state[name][:, :3] -= origin
    return state


def reset_handover(env, env_ids, shift, states=None, share=0.0):
    """New racks and tube. With states (file from check_handover.py --save) a share of the episodes starts somewhere in the
    middle of a scripted handover. The whole sequence is too long to find it by trying."""
    reset_racks(env, env_ids, shift)
    _handed_flag(env)[env_ids] = False
    if states is None or share == 0.0:
        return
    if not hasattr(env, "_start_states"):
        env._start_states = {k: v.to(env.device) for k, v in torch.load(states).items()}
    ids = env_ids[torch.rand(len(env_ids), device=env.device) < share]
    if len(ids) == 0:
        return
    data = env._start_states
    pick = torch.randint(len(data["hole"]), (len(ids),), device=env.device)
    joints = data["joints"][pick]
    robot = env.scene["robot"]
    robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=ids)
    robot.set_joint_position_target(joints, env_ids=ids)
    for name in ["object", "start_rack", "goal_rack"]:
        pose = data[name][pick].clone()
        pose[:, :3] += env.scene.env_origins[ids]
        env.scene[name].write_root_pose_to_sim(pose, ids)
    env.scene["object"].write_root_velocity_to_sim(torch.zeros(len(ids), 6, device=env.device), ids)
    goal_hole(env)[ids] = data["hole"][pick]
    was_lifted(env)[ids] = data["lifted"][pick]
    _handed_flag(env)[ids] = data["handed"][pick]


# ---------- helpers ----------

def tool(env, side):
    """Point between the fingertips, env frame."""
    robot = env.scene["robot"]
    i = robot.find_bodies(f"openarm_{side}_hand")[0][0]
    ahead = torch.zeros(env.num_envs, 3, device=env.device)
    ahead[:, 2] = TOOL
    return robot.data.body_link_pos_w[:, i] + quat_apply(robot.data.body_link_quat_w[:, i], ahead) - env.scene.env_origins


def grasp_from_tool(env, side):
    return tube(env) + GRASP[side] * tube_axis(env) - tool(env, side)


def opening(env, side):
    """0 = fingers on the tube, 1 = open."""
    robot = env.scene["robot"]
    ids = robot.find_joints(f"openarm_{side}_finger_joint.*")[0]
    return ((robot.data.joint_pos[:, ids].mean(dim=-1) - RADIUS[side]) / (OPEN[side] - RADIUS[side])).clamp(0.0, 1.0)


def holds(env, side):
    return (grasp_from_tool(env, side).norm(dim=-1) < 0.015) & (opening(env, side) < 0.15)


def handed_over(env):
    """Once true for the rest of the episode: the right hand alone has held the tube in the air."""
    flag = _handed_flag(env)
    flag |= holds(env, "right") & (opening(env, "left") > 0.4) & (height(env) > 0.05) & was_lifted(env) & (env.episode_length_buf > 1)
    return flag


def tube_placed(env):
    h = height(env)
    ok = (hole_distance(env) < 0.006) & (h < 0.005) & (tube_axis(env)[:, 2] > 0.95) & (opening(env, "right") > 0.5)
    return ok & handed_over(env)


def measure(env):
    """Extra numbers for evaluate_lab.py."""
    robot = env.scene["robot"]
    ids = robot.find_bodies("openarm_(left|right)_hand")[0]
    return {
        "speed": robot.data.body_lin_vel_w[:, ids].norm(dim=-1).amax(dim=-1),  # the faster hand
        "distance to the middle of the hole (mm)": hole_distance(env) * 1000,
        "handed over (1 = yes)": handed_over(env).float(),
    }


# ---------- observations ----------

def tool_pos(env, side):
    return tool(env, side)


def tool_velocity(env, side):
    return env.action_manager.get_term(f"{side}_arm").velocity


def fingers(env):
    return torch.stack([opening(env, "left"), opening(env, "right")], dim=-1)


def grasp_close(env, side, limit=0.03):
    """The last 3 cm magnified."""
    return (grasp_from_tool(env, side) / limit).clamp(-1.0, 1.0)


def hole_close(env, limit=0.03):
    return (hole_from_tube(env) / limit).clamp(-1.0, 1.0)


def meet_from_tube(env):
    return torch.tensor(MEET, device=env.device) - tube(env)


def phase(env):
    """What already happened in this episode."""
    return torch.stack([was_lifted(env), handed_over(env)], dim=-1).float()


# ---------- rewards ----------
# Everything before the handover counts as done afterwards, so the policy never loses reward by going on.

def _or_handed(env, value):
    return torch.where(handed_over(env), 1.0, value)


def near(env, side, std):
    return 1.0 - torch.tanh(grasp_from_tool(env, side).norm(dim=-1) / std)


def grasped(env, side):
    """Closing the gripper with the tube between the fingers."""
    return (grasp_from_tool(env, side).norm(dim=-1) < 0.012).float() * (1.0 - opening(env, side))


def at_meet(env):
    """1 within 2 cm of the handover point, 0 from 6 cm on."""
    return ((0.06 - meet_from_tube(env).norm(dim=-1)) / 0.04).clamp(0.0, 1.0) * was_lifted(env) * upright(env)


def left_near(env, std):
    return _or_handed(env, near(env, "left", std))


def left_grasped(env):
    return _or_handed(env, grasped(env, "left"))


def to_meet(env):
    distance = meet_from_tube(env).norm(dim=-1)
    return _or_handed(env, lifted(env) * was_lifted(env) * (0.6 * (1.0 - distance / 0.3).clamp(min=0.0) + 0.4 * (1.0 - torch.tanh(distance / 0.03))))


def right_near(env, std):
    return _or_handed(env, at_meet(env) * near(env, "right", std))


def right_grasped(env):
    return _or_handed(env, at_meet(env) * grasped(env, "right"))


def left_lets_go(env):
    """Half of it for the command, only while the right hand holds the tube."""
    command = (env.action_manager.action[:, 6] >= 0.0).float()
    return _or_handed(env, at_meet(env) * holds(env, "right") * 0.5 * (opening(env, "left") + command))


def handed(env):
    return handed_over(env).float()


def carry(env, max_distance=0.35):
    return handed_over(env) * lifted(env) * (1.0 - hole_distance(env) / max_distance).clamp(min=0.0)


def carry_fine(env, std):
    return handed_over(env) * lifted(env) * (1.0 - torch.tanh(hole_distance(env) / std))


def into_hole(env):
    return handed_over(env) * inserted(env)


def right_lets_go(env):
    deep = (hole_distance(env) < 0.008) & (height(env) < RACK_HEIGHT - 0.030) & handed_over(env)
    command = (env.action_manager.action[:, 7] >= 0.0).float()
    return deep * 0.5 * (opening(env, "right") + command)


def placed(env):
    return tube_placed(env).float()


def hands_away(env):
    """Left hand back at its start after the handover, right hand away from the placed tube."""
    start = torch.tensor(START["left"], device=env.device)
    left = handed_over(env) * (1.0 - torch.tanh((start - tool(env, "left")).norm(dim=-1) / 0.1))
    right = tube_placed(env) * (grasp_from_tool(env, "right").norm(dim=-1) / 0.08).clamp(0.0, 1.0)
    return 0.5 * (left + right)


def arm_action_size(env):
    return (env.action_manager.action[:, :6].abs() - 1.0).clamp(0.0, 5.0).square().sum(dim=-1)


def gripper_action_excess(env, limit=1.0):
    return (env.action_manager.action[:, 6:].abs() - limit).clamp(min=0.0).square().sum(dim=-1)
