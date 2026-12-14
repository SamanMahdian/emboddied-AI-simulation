"""Renders the README images (no window needed) and checks the scripted pick and place.

    python render_media.py

On Linux without a display: MUJOCO_GL=egl python render_media.py
"""
import os

import imageio
import mujoco
import numpy as np

import ik

HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(HERE, "media")
os.makedirs(MEDIA, exist_ok=True)

model = mujoco.MjModel.from_xml_path(os.path.join(HERE, "models", "scene.xml"))
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, 360, 480)
mujoco.mj_resetDataKeyframe(model, data, 0)
mujoco.mj_forward(model, data)

renderer.update_scene(data, camera="front")
imageio.imwrite(os.path.join(MEDIA, "scene.png"), renderer.render())

OPEN, CLOSED = 255, 0
beaker = data.body("beaker").xpos.copy()
target = data.site("target").xpos.copy()
target[2] = beaker[2] + 0.002
frames = []


def move_to(pos, gripper, seconds=1.0):
    q_start = data.ctrl[:7].copy()
    q_goal = ik.solve(model, data.qpos[:7], pos, ik.tool_rotation(0.0))
    n = int(seconds / model.opt.timestep)
    for i in range(n):
        s = min(1.0, i / (0.7 * n))
        s = 3 * s**2 - 2 * s**3
        data.ctrl[:7] = q_start + s * (q_goal - q_start)
        data.ctrl[7] = gripper
        mujoco.mj_step(model, data)
        if i % 33 == 0:
            renderer.update_scene(data, camera="front")
            frames.append(renderer.render())


up = np.array([0, 0, 0.15])
move_to(beaker + up, OPEN)
move_to(beaker, OPEN)
move_to(beaker, CLOSED, 0.8)
move_to(beaker + up, CLOSED)
move_to(target + up, CLOSED)
move_to(target, CLOSED)
move_to(target, OPEN, 0.8)
move_to(target + up, OPEN)

err = np.linalg.norm(data.body("beaker").xpos[:2] - target[:2]) * 1000
print(f"beaker placed {err:.1f} mm from the target center")
imageio.mimsave(os.path.join(MEDIA, "pick_place.gif"), frames, fps=15, loop=0)
print(f"saved media/scene.png and media/pick_place.gif ({len(frames)} frames)")
