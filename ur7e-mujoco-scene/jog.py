"""Jog the UR7e tool in Cartesian space with the keyboard.

    python jog.py

Keys (click the viewer window first):
    arrow up / down     tool +x / -x
    arrow left / right  tool +y / -y
    page up / down      tool +z / -z
    insert / delete     close / open gripper
    home                back to home pose
Step size is 1 cm. Tool orientation stays pointing down.

Note: on some setups the viewer uses the arrow keys itself when the sim is
paused, so keep it running.
"""
import os
import time

import mujoco
import mujoco.viewer
import numpy as np

import ik

HERE = os.path.dirname(os.path.abspath(__file__))
STEP = 0.01

# GLFW key codes
KEYS = {
    265: np.array([STEP, 0, 0]),    # up
    264: np.array([-STEP, 0, 0]),   # down
    263: np.array([0, STEP, 0]),    # left
    262: np.array([0, -STEP, 0]),   # right
    266: np.array([0, 0, STEP]),    # page up
    267: np.array([0, 0, -STEP]),   # page down
}
KEY_CLOSE, KEY_OPEN, KEY_HOME = 260, 261, 268

model = mujoco.MjModel.from_xml_path(os.path.join(HERE, "models", "scene.xml"))
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)

tcp = model.site(ik.TCP).id
home_pos = data.site_xpos[tcp].copy()
down = data.site_xmat[tcp].reshape(3, 3).copy()
target = home_pos.copy()


def on_key(key):
    global target
    if key in KEYS:
        target = target + KEYS[key]
    elif key == KEY_CLOSE:
        data.ctrl[6] = 0.7
    elif key == KEY_OPEN:
        data.ctrl[6] = 0.0
    elif key == KEY_HOME:
        target = home_pos.copy()
    else:
        return
    data.ctrl[:6] = ik.solve(model, data.qpos[:6], target, down)
    print(f"target {np.round(target, 3)}  gripper {data.ctrl[6]:.1f}")


with mujoco.viewer.launch_passive(model, data, key_callback=on_key) as viewer:
    while viewer.is_running():
        start = time.time()
        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(max(0, model.opt.timestep - (time.time() - start)))
