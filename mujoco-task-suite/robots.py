"""The two robots of the suite and everything that differs between them.

Both scenes put the robot base at the world origin with the table top at z = 0,
so the tasks can use the same object positions for both.
"""
import os
from dataclasses import dataclass

import mujoco
import numpy as np

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


@dataclass
class Robot:
    name: str
    scene: str            # scene xml with table, beaker, target and the "front" camera
    n: int                # arm joints
    tcp: str              # site between the fingertips
    home: np.ndarray
    down: np.ndarray      # TCP rotation for "tool down, fingers close along world x"
    grip_ctrl: int        # gripper actuator index
    grip_open: float
    grip_closed: float
    grip_half: float      # ctrl value for ~60 mm opening (drawer handle)
    null_gain: float      # null-space pull to home in IK (only matters for 7 joints)

    def tool_rotation(self, yaw=0.0):
        return rot_z(yaw) @ self.down

    def ik(self, model, q_start, pos, rot, iters=100, damping=1e-4):
        """Damped least squares, with a pull to home in the null space (Panda has 7 joints)."""
        data = mujoco.MjData(model)
        data.qpos[:self.n] = q_start
        site = model.site(self.tcp).id
        jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
        lo, hi = model.jnt_range[:self.n, 0], model.jnt_range[:self.n, 1]
        for _ in range(iters):
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            R = data.site_xmat[site].reshape(3, 3)
            err = np.concatenate([pos - data.site_xpos[site],
                                  0.5 * sum(np.cross(R[:, i], rot[:, i]) for i in range(3))])
            if np.linalg.norm(err) < 1e-5:
                break
            mujoco.mj_jacSite(model, data, jp, jr, site)
            J = np.vstack([jp, jr])[:, :self.n]
            Jinv = J.T @ np.linalg.inv(J @ J.T + damping * np.eye(6))
            dq = Jinv @ err
            if self.null_gain:
                dq += (np.eye(self.n) - Jinv @ J) @ (self.null_gain * (self.home - data.qpos[:self.n]))
            data.qpos[:self.n] = np.clip(data.qpos[:self.n] + dq, lo, hi)
        return data.qpos[:self.n].copy()


ROBOTS = {
    "ur7e": Robot(
        name="ur7e",
        scene=os.path.join(REPO, "ur7e-mujoco-scene", "models", "scene.xml"),
        n=6, tcp="gripper_grip_site",
        home=np.array([3.1416, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]),
        down=np.diag([1.0, -1.0, -1.0]),
        grip_ctrl=6, grip_open=0.0, grip_closed=0.7, grip_half=0.4, null_gain=0.0),
    "panda": Robot(
        name="panda",
        scene=os.path.join(REPO, "franka-mujoco-scene", "models", "scene.xml"),
        n=7, tcp="tcp",
        home=np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853]),
        down=np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float),
        grip_ctrl=7, grip_open=255.0, grip_closed=0.0, grip_half=200.0, null_gain=0.1),
}
