"""Damped least squares IK for the Panda TCP, with a null-space pull to home.

The Panda has 7 joints for a 6D target, so there is one joint's worth of
freedom left (the elbow can swing). Without anything to fix it the solution
drifts from call to call, so the null space pulls the arm gently back to the
home posture.
"""
import mujoco
import numpy as np

TCP = "tcp"
N = 7
HOME = np.array([0, 0, 0, -1.57079, 0, 1.57079, -0.7853])
# tool pointing down, fingers closing along world x (the hand frame at home)
DOWN = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float)


def rot_z(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def tool_rotation(yaw=0.0):
    return rot_z(yaw) @ DOWN


def solve(model, q_start, target_pos, target_rot, iters=100, damping=1e-4, rest=HOME, null_gain=0.1):
    data = mujoco.MjData(model)
    data.qpos[:N] = q_start
    site = model.site(TCP).id
    jp, jr = np.zeros((3, model.nv)), np.zeros((3, model.nv))
    lo, hi = model.jnt_range[:N, 0], model.jnt_range[:N, 1]
    for _ in range(iters):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        pos_err = target_pos - data.site_xpos[site]
        rot = data.site_xmat[site].reshape(3, 3)
        rot_err = 0.5 * sum(np.cross(rot[:, i], target_rot[:, i]) for i in range(3))
        err = np.concatenate([pos_err, rot_err])
        if np.linalg.norm(err) < 1e-5:
            break
        mujoco.mj_jacSite(model, data, jp, jr, site)
        J = np.vstack([jp, jr])[:, :N]
        Jinv = J.T @ np.linalg.inv(J @ J.T + damping * np.eye(6))
        dq = Jinv @ err + (np.eye(N) - Jinv @ J) @ (null_gain * (rest - data.qpos[:N]))
        data.qpos[:N] = np.clip(data.qpos[:N] + dq, lo, hi)
    return data.qpos[:N].copy()
