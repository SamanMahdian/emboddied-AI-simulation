"""Actions, observations and resets for the mobile robot. The tube terms come from tube_mdp."""
import torch

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from .actions import ToolVelocityAction, ToolVelocityActionCfg
from .tube_mdp import (  # noqa: F401
    CLEAR, TOOL, BinaryJointPositionActionCfg, cap_from_tool, goal_hole, finger_opening, fingers, height, hole_distance, hole_from_tube,
    last_action, magnified, measure, reset_racks, reset_scene_to_default, time_out, tool_pos, tool_w, tube, tube_axis,
    tool_velocity, tube_lost, tube_placed, was_lifted,
)

BASE_JOINTS = ["dummy_base_prismatic_x_joint", "dummy_base_prismatic_y_joint"]


# ---------- actions ----------

class BaseVelocityAction(ActionTerm):
    """The policy gives the wanted speed of the base in x and y (-1 to 1 = -max_speed to max_speed). Speed and
    acceleration are limited, and the base stops at the edge of its area."""

    cfg: "BaseVelocityActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._ids = self._asset.find_joints(BASE_JOINTS, preserve_order=True)[0]
        self._raw = torch.zeros(self.num_envs, 2, device=self.device)
        self.velocity = torch.zeros(self.num_envs, 2, device=self.device)
        self._low, self._high = (torch.tensor(v, device=self.device) for v in cfg.area)
        self._dt = env.step_dt

    @property
    def action_dim(self):
        return 2

    @property
    def raw_actions(self):
        return self._raw

    @property
    def processed_actions(self):
        return self.velocity

    def process_actions(self, actions):
        self._raw[:] = actions
        wanted = actions.clamp(-1.0, 1.0) * self.cfg.max_speed
        wanted = wanted * (self.cfg.max_speed / wanted.norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0)
        change = wanted - self.velocity
        step = self.cfg.max_accel * self._dt
        self.velocity += change * (step / change.norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0)
        position = self._asset.data.joint_pos[:, self._ids]
        out = ((position <= self._low) & (self.velocity < 0)) | ((position >= self._high) & (self.velocity > 0))
        self.velocity[out] = 0.0

    def apply_actions(self):
        self._asset.set_joint_velocity_target(self.velocity, joint_ids=self._ids)

    def reset(self, env_ids=None):
        self._raw[env_ids] = 0.0
        self.velocity[env_ids] = 0.0


@configclass
class BaseVelocityActionCfg(ActionTermCfg):
    class_type: type = BaseVelocityAction
    max_speed: float = 0.4  # m/s
    max_accel: float = 0.25  # m/s^2
    area: tuple = ((-0.05, -1.15), (0.05, 1.15))  # x, y of the base, m


class MobileToolVelocityAction(ToolVelocityAction):
    """ToolVelocityAction, but start, workspace and target are relative to the moving base. While the base drives,
    the gripper goes with it."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._base_id = self._asset.find_bodies(cfg.base_body)[0][0]

    def base(self):
        """Base position in the frame of the robot root (fixed to the floor)."""
        return self._asset.data.body_link_pos_w[:, self._base_id] - self._asset.data.root_pos_w

    def process_actions(self, actions):
        self._raw_actions[:] = actions
        wanted = self._raw_actions * self.cfg.max_speed
        wanted = wanted * (self.cfg.max_speed / wanted.norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0)
        change = wanted - self.velocity
        step = self.cfg.max_accel * self._dt
        self.velocity += change * (step / change.norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0)
        target = torch.clamp(self._target + self.velocity * self._dt, self._low, self._high)
        now, _ = self._compute_frame_pose()
        now = now - self.base()
        target = now + torch.clamp(target - now, -self.cfg.max_lead, self.cfg.max_lead)
        self.velocity[:] = torch.where((target - self._target).abs() < 1e-6, 0.0, self.velocity)
        self._target[:] = target

    def apply_actions(self):
        # on every physics step, so the arm follows the base right away
        self._ik_controller.set_command(torch.cat([self._target + self.base(), self._down], dim=-1))
        super().apply_actions()


@configclass
class MobileToolVelocityActionCfg(ToolVelocityActionCfg):
    class_type: type = MobileToolVelocityAction
    base_body: str = "base_link"


# ---------- resets ----------

def reset_base(env, env_ids, y_range):
    """Base somewhere between the benches."""
    robot = env.scene["robot"]
    ids = robot.find_joints(BASE_JOINTS, preserve_order=True)[0]
    joints = robot.data.default_joint_pos[env_ids].clone()
    joints[:, ids[1]] = torch.empty(len(env_ids), device=env.device).uniform_(*y_range)
    robot.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=env_ids)
    robot.set_joint_position_target(joints, env_ids=env_ids)


# ---------- observations ----------

def base_pos(env):
    robot = env.scene["robot"]
    return robot.data.joint_pos[:, robot.find_joints(BASE_JOINTS, preserve_order=True)[0]]


def base_velocity(env):
    return env.action_manager.get_term("base").velocity


def tool_from_base(env):
    return env.action_manager.get_term("arm")._target


def tube_from_base(env):
    """Where the tube is, seen from the base: tells the policy where to drive."""
    return tube(env)[:, :2] - base_pos(env)


def hole_from_base(env):
    return goal_hole(env)[:, :2] - base_pos(env)


def lifted_flag(env):
    """1 once the tube has been out of its rack."""
    return was_lifted(env).float().unsqueeze(-1)


def base_speed(env):
    return env.action_manager.get_term("base").velocity.norm(dim=-1)
