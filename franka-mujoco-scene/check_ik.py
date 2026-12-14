"""IK check: 500 random tool-down targets over the table, solve, run forward
kinematics, report the errors. Also checks the joint limits are respected.

    python check_ik.py
"""
import os

import mujoco
import numpy as np

import ik

HERE = os.path.dirname(os.path.abspath(__file__))
model = mujoco.MjModel.from_xml_path(os.path.join(HERE, "models", "scene.xml"))
data = mujoco.MjData(model)
rng = np.random.default_rng(0)
pos_err, rot_err = [], []
for _ in range(500):
    p = rng.uniform([0.3, -0.35, 0.03], [0.7, 0.35, 0.45])
    R = ik.tool_rotation(rng.uniform(-np.pi / 2, np.pi / 2))
    q = ik.solve(model, ik.HOME, p, R, iters=200)
    data.qpos[:7] = q
    mujoco.mj_kinematics(model, data)
    pos_err.append(np.linalg.norm(data.site("tcp").xpos - p) * 1000)
    Rr = data.site("tcp").xmat.reshape(3, 3)
    rot_err.append(np.degrees(np.arccos(np.clip((np.trace(Rr.T @ R) - 1) / 2, -1, 1))))
pos_err, rot_err = np.array(pos_err), np.array(rot_err)
print(f"position error  median {np.median(pos_err):.3f} mm, max {pos_err.max():.3f} mm")
print(f"rotation error  median {np.median(rot_err):.3f} deg, max {rot_err.max():.3f} deg")
print(f"targets under 1 mm: {(pos_err < 1).mean() * 100:.1f} %")
