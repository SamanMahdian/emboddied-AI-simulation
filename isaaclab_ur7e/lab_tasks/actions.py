"""Straight-line motion of the gripper: the policy moves the tool in x, y and z, the gripper keeps pointing down.

The policy output is the wanted speed (-1 to 1 = -max_speed to max_speed). Speed and acceleration are limited here, so
the policy can't move the arm faster or jerk it. Real robots offer the same kind of Cartesian control.
"""
import torch

from isaaclab.controllers import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions import DifferentialInverseKinematicsActionCfg
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
from isaaclab.utils import configclass


class ToolVelocityAction(DifferentialInverseKinematicsAction):
    cfg: "ToolVelocityActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        n = self.num_envs
        self.velocity = torch.zeros(n, 3, device=self.device)  # m/s, after the limits
        self._target = torch.tensor(cfg.start, device=self.device).repeat(n, 1)
        self._down = torch.tensor(cfg.orientation, device=self.device).repeat(n, 1)
        self._low, self._high = (torch.tensor(v, device=self.device) for v in cfg.workspace)
        self._dt = env.step_dt

    @property
    def action_dim(self):
        return 3

    def process_actions(self, actions):
        self._raw_actions[:] = actions
        wanted = self._raw_actions * self.cfg.max_speed
        wanted = wanted * (self.cfg.max_speed / wanted.norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0)
        change = wanted - self.velocity
        step = self.cfg.max_accel * self._dt
        self.velocity += change * (step / change.norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1.0)
        target = torch.clamp(self._target + self.velocity * self._dt, self._low, self._high)
        # never far ahead of the real gripper, otherwise it would press harder and harder when something blocks it
        now, _ = self._compute_frame_pose()
        target = now + torch.clamp(target - now, -self.cfg.max_lead, self.cfg.max_lead)
        self.velocity[:] = torch.where((target - self._target).abs() < 1e-6, 0.0, self.velocity)
        self._target[:] = target
        self._ik_controller.set_command(torch.cat([self._target, self._down], dim=-1))

    def reset(self, env_ids=None):
        super().reset(env_ids)
        env_ids = slice(None) if env_ids is None else env_ids
        self.velocity[env_ids] = 0.0
        self._target[env_ids] = torch.tensor(self.cfg.start, device=self.device)


@configclass
class ToolVelocityActionCfg(DifferentialInverseKinematicsActionCfg):
    class_type: type = ToolVelocityAction
    controller: DifferentialIKControllerCfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls")
    start: tuple = (0.45, 0.0, 0.32)  # tool position in the start pose, robot frame
    orientation: tuple = (0.0, 1.0, 0.0, 0.0)  # pointing down
    workspace: tuple = ((0.30, -0.35, 0.095), (0.65, 0.35, 0.32))
    max_speed: float = 0.20  # m/s
    max_accel: float = 1.0  # m/s^2
    max_lead: float = 0.03  # m
