"""When is a skill finished? Used by the tests of the single skills and by the behavior tree."""
import torch

from isaaclab.managers import SceneEntityCfg

from . import balance, mdp, pour_mdp, weigh_mdp


def put_down(env, name, goal_w, support, tolerance):
    """This beaker stands upright near the goal and the gripper has moved back."""
    pos = env.scene[name].data.root_pos_w
    near = (pos - goal_w)[:, :2].norm(dim=-1) < tolerance
    standing = (pos[:, 2] - env.scene.env_origins[:, 2] - support - weigh_mdp.H / 2).abs() < 0.01
    upright = pour_mdp.axis_w(env, name)[:, 2] > 0.95
    away = mdp.grasp_distance(env, 0.07, SceneEntityCfg(name)) > 0.8 * weigh_mdp.CLEAR
    return near & standing & upright & away & (mdp.gripper_pos(env)[:, 0] < 0.2)


def placed(env, name="object"):
    """Within 3 cm, then the whole bottom of the beaker (43 mm radius) is on the plate (75 mm radius)."""
    return put_down(env, name, balance.point_w(env, balance.PLATE), balance.HEIGHT, 0.03)


def poured(env):
    """Beads in the other beaker, nothing spilled, and the own beaker upright again in the gripper."""
    return pour_mdp.poured_right(env) & finished_pouring(env)


def finished_pouring(env):
    """What the robot can know by itself: enough beads are over, the beaker is upright again and the arm moves slowly."""
    upright = (pour_mdp.axis_w(env)[:, 2] > 0.95) & (pour_mdp.enough(env) > 0)
    return upright & (pour_mdp.tool_level(env) > 0.5) & (mdp.tcp_speed(env) < 0.15)


def returned(env, command="object_pose"):
    """Within 4 cm, it only has to stand free on the table again."""
    return put_down(env, "object", mdp.command_pos_w(env, command), 0.0, 0.04)


SUCCESS = {"place": placed, "look": weigh_mdp.sees_display, "ready": weigh_mdp.at_start_pose, "pour": poured, "return": returned}


def fallen(env, name):
    return torch.logical_or(pour_mdp.axis_w(env, name)[:, 2] < 0.2, env.scene[name].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2] < 0.0)
