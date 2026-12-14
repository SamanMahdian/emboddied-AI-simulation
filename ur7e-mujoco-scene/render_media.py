"""Renders the images used in the README (no window needed).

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

# 1) still image of the scene
renderer.update_scene(data, camera="front")
imageio.imwrite(os.path.join(MEDIA, "scene.png"), renderer.render())

# 2) scripted pick: above beaker -> down -> close -> lift -> over target -> down -> open
tcp = model.site(ik.TCP).id
down = data.site_xmat[tcp].reshape(3, 3).copy()
beaker = data.body("beaker").xpos.copy()
target = data.site("target").xpos.copy()
target[2] = beaker[2] + 0.002  # put it down at the same height it was picked

frames = []


def move_to(pos, gripper, seconds=1.0):
    q_start = data.ctrl[:6].copy()
    q_goal = ik.solve(model, data.qpos[:6], pos, down)
    n = int(seconds / model.opt.timestep)
    for i in range(n):
        s = min(1.0, i / (0.7 * n))
        s = 3 * s**2 - 2 * s**3  # smooth start and stop
        data.ctrl[:6] = q_start + s * (q_goal - q_start)
        data.ctrl[6] = gripper
        mujoco.mj_step(model, data)
        if i % 33 == 0:  # ~15 fps
            renderer.update_scene(data, camera="front")
            frames.append(renderer.render())


up = np.array([0, 0, 0.15])
move_to(beaker + up, 0.0)
move_to(beaker, 0.0)
move_to(beaker, 0.7, 0.8)  # close
move_to(beaker + up, 0.7)
move_to(target + up, 0.7)
move_to(target, 0.7)
move_to(target, 0.0, 0.8)  # open
move_to(target + up, 0.0)

print(f"beaker ended at {np.round(data.body('beaker').xpos, 3)}, target {np.round(target, 3)}")
imageio.mimsave(os.path.join(MEDIA, "pick_place.gif"), frames, fps=15, loop=0)
print(f"saved media/scene.png and media/pick_place.gif ({len(frames)} frames)")
