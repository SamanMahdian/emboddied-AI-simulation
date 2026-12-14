"""Small damped least squares IK for the UR7e tool point (gripper TCP).

Nothing fancy: 6 arm joints, position + orientation error, fixed number of
iterations. Good enough for jogging and scripted motions in this scene.
"""
import mujoco
import numpy as np

TCP = "gripper_grip_site"


def solve(model, q_start, target_pos, target_rot, iters=100, damping=1e-4):
    """Returns 6 arm joint angles that put the TCP at target_pos with rotation target_rot (3x3)."""
    data = mujoco.MjData(model)
    data.qpos[: len(q_start)] = q_start
    site = model.site(TCP).id
    jac_pos = np.zeros((3, model.nv))
    jac_rot = np.zeros((3, model.nv))

    for _ in range(iters):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)

        pos_err = target_pos - data.site_xpos[site]
        rot = data.site_xmat[site].reshape(3, 3)
        rot_err = 0.5 * sum(np.cross(rot[:, i], target_rot[:, i]) for i in range(3))
        err = np.concatenate([pos_err, rot_err])
        if np.linalg.norm(err) < 1e-5:
            break

        mujoco.mj_jacSite(model, data, jac_pos, jac_rot, site)
        J = np.vstack([jac_pos, jac_rot])[:, :6]
        dq = J.T @ np.linalg.solve(J @ J.T + damping * np.eye(6), err)
        data.qpos[:6] += dq

    return data.qpos[:6].copy()
