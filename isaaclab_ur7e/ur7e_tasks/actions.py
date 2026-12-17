"""Joint position action with a speed limit, like the safety limits in a real robot controller.

The policy still sends joint targets. Between the policy and the joints this makes sure that
  - no joint gets faster than max_joint_speed,
  - speed changes slowly (max_joint_accel), also when stopping,
  - the point between the fingertips stays under max_tcp_speed,
  - for pouring: from pour_from on, wrist_3 tilts further only with pour_speed. Turning back is not slowed down.
A penalty in the reward didn't work for this: being early on the spot always paid more.
"""
import torch

from isaaclab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from . import mdp
from .robot import FLANGE_BODY


class SpeedLimitedJointPositionAction(JointPositionAction):
    cfg: "SpeedLimitedJointPositionActionCfg"

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._target = self._asset.data.default_joint_pos[:, self._joint_ids].clone()  # what the joints get
        self._speed = torch.zeros_like(self._target)
        self._flange = self._asset.find_bodies(FLANGE_BODY)[0][0]
        self.pour_speed = cfg.pour_speed  # a number, or one value per env for tests

    def reset(self, env_ids=None):
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self._target[ids] = self._asset.data.default_joint_pos[ids][:, self._joint_ids]
        self._speed[ids] = 0.0

    def roll(self):
        """How far the gripper is turned around its own axis, 0 = like in the start pose (horizontal gripper), rad."""
        quat = self._asset.data.body_link_quat_w[:, self._flange]
        axis = mdp.tool_axis_w(self._env)
        side = torch.stack([axis[:, 1], -axis[:, 0], torch.zeros_like(axis[:, 0])], dim=-1)
        up = quat_apply(quat, quat.new_tensor(self.cfg.up_axis).expand(len(quat), 3))
        return torch.atan2((up * side).sum(-1), up[:, 2])

    def tcp_jacobian(self):
        """Linear velocity of the TCP per joint speed, (envs, 3, joints). The robot base is fixed."""
        jac = self._asset.root_physx_view.get_jacobians()[:, self._flange - 1][:, :, self._joint_ids]
        arm = mdp.tcp_pos_w(self._env) - self._asset.data.body_link_pos_w[:, self._flange]
        return jac[:, :3] + torch.cross(jac[:, 3:], arm.unsqueeze(-1).expand(-1, -1, jac.shape[-1]), dim=1)

    def apply_actions(self):
        dt, accel = self._env.physics_dt, self.cfg.max_joint_accel
        error = self.processed_actions - self._target
        # fastest speed from which the joint can still stop in time
        wanted = error.sign() * torch.minimum((2 * accel * error.abs()).sqrt(), error.abs() / dt)
        wanted = wanted.clamp(-self.cfg.max_joint_speed, self.cfg.max_joint_speed)
        if self.pour_speed is not None:  # wrist_3 is the last joint, positive = tilt further
            slow = torch.minimum(wanted[:, -1], torch.as_tensor(self.pour_speed, device=wanted.device))
            wanted[:, -1] = torch.where(self.roll() > self.cfg.pour_from, slow, wanted[:, -1])
        speed = self._speed + (wanted - self._speed).clamp(-accel * dt, accel * dt)
        tcp = torch.bmm(self.tcp_jacobian(), speed.unsqueeze(-1)).squeeze(-1).norm(dim=-1, keepdim=True)
        self._speed = speed * (self.cfg.max_tcp_speed / tcp.clamp(min=1e-6)).clamp(max=1.0)
        # if something blocks the arm, the target waits instead of pushing harder and harder
        pos = self._asset.data.joint_pos[:, self._joint_ids]
        self._target = (self._target + self._speed * dt).clamp(pos - self.cfg.max_lead, pos + self.cfg.max_lead)
        self._asset.set_joint_position_target(self._target, joint_ids=self._joint_ids)


@configclass
class SpeedLimitedJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = SpeedLimitedJointPositionAction
    max_tcp_speed: float = 0.25    # m/s
    max_joint_speed: float = 0.8   # rad/s
    max_joint_accel: float = 2.0   # rad/s^2
    max_lead: float = 0.15         # rad, how far the target may be ahead of the joint
    pour_speed: float | None = None  # rad/s, None = no extra limit
    pour_from: float = 0.96          # rad, 55 deg. It needs about 10 deg to slow down, beads flow from about 75 deg
    up_axis: tuple = (0.0, 0.0, 0.0)  # axis of the flange that points up in the start pose, needed with pour_speed
