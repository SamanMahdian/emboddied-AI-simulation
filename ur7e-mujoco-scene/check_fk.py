"""Compares the MuJoCo model with UR's official DH parameters.

Samples random joint angles, computes the flange position with the DH table
and with MuJoCo, and prints the difference. Should be ~0 after build_model.py.

    python check_fk.py
"""
import os
import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# UR5e / UR7e (same table on universal-robots.com, "DH parameters for calculations
# of kinematics and dynamics")
DH_A = [0, -0.425, -0.3922, 0, 0, 0]
DH_D = [0.1625, 0, 0, 0.1333, 0.0997, 0.0996]
DH_ALPHA = [np.pi / 2, 0, 0, np.pi / 2, -np.pi / 2, 0]


def dh_fk(q):
    T = np.eye(4)
    for i in range(6):
        ct, st = np.cos(q[i]), np.sin(q[i])
        ca, sa = np.cos(DH_ALPHA[i]), np.sin(DH_ALPHA[i])
        T = T @ np.array([
            [ct, -st * ca, st * sa, DH_A[i] * ct],
            [st, ct * ca, -ct * sa, DH_A[i] * st],
            [0, sa, ca, DH_D[i]],
            [0, 0, 0, 1],
        ])
    return T


model = mujoco.MjModel.from_xml_path(os.path.join(HERE, "models", "ur7e_2f140.xml"))
data = mujoco.MjData(model)
flange = model.site("attachment_site").id

rng = np.random.default_rng(0)
errors = []
for _ in range(1000):
    q = rng.uniform(-np.pi, np.pi, size=6)
    data.qpos[:6] = q
    mujoco.mj_kinematics(model, data)
    errors.append(np.linalg.norm(dh_fk(q)[:3, 3] - data.site_xpos[flange]))

errors = np.array(errors) * 1000  # mm
print(f"flange position error over {len(errors)} random poses:")
print(f"  mean {errors.mean():.3f} mm, max {errors.max():.3f} mm")
