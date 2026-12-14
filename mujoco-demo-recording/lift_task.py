"""Beaker lift task shared by the demo recorder (this folder) and the
imitation learning project (beaker-lift-imitation).

Control runs at 20 Hz. An action is 7 numbers:
    6 joint target changes [rad] + 1 gripper command (0 open, 1 closed)
"""
import os
import sys

import mujoco
import numpy as np

SCENE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ur7e-mujoco-scene")
sys.path.append(SCENE_DIR)
import ik  # noqa: E402

FRAME_SKIP = 25            # 20 Hz control
MAX_STEPS = 160            # 8 s
BEAKER_LOW = np.array([0.35, -0.20])
BEAKER_HIGH = np.array([0.60, 0.25])
LIFT_HEIGHT = 0.10         # success if the beaker is 10 cm up at the end
GRIPPER_CLOSED = 0.7       # finger_joint ctrl


class LiftTask:
    def __init__(self, render=False):
        self.model = mujoco.MjModel.from_xml_path(os.path.join(SCENE_DIR, "models", "scene.xml"))
        self.data = mujoco.MjData(self.model)
        self.tcp = self.model.site(ik.TCP).id
        self.beaker_adr = self.model.joint("beaker").qposadr[0]
        self.finger_adr = self.model.joint("gripper_finger_joint").qposadr[0]
        self.renderer = mujoco.Renderer(self.model, 360, 480) if render else None
        self.z0 = 0.0
        self.steps = 0

    def reset(self, rng):
        m, d = self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, 0)
        xy = rng.uniform(BEAKER_LOW, BEAKER_HIGH)
        d.qpos[self.beaker_adr:self.beaker_adr + 3] = [xy[0], xy[1], 0.0475]
        mujoco.mj_forward(m, d)
        self.z0 = d.body("beaker").xpos[2]
        self.down = d.site_xmat[self.tcp].reshape(3, 3).copy()
        self.steps = 0
        return self.obs()

    def obs(self):
        d = self.data
        tcp = d.site_xpos[self.tcp]
        beaker = d.body("beaker").xpos
        return np.concatenate([
            d.qpos[:6],
            [d.qpos[self.finger_adr]],
            tcp,
            beaker,
            beaker - tcp,
        ]).astype(np.float32)

    def step(self, action):
        d = self.data
        d.ctrl[:6] = d.ctrl[:6] + np.clip(action[:6], -0.1, 0.1)
        d.ctrl[6] = GRIPPER_CLOSED if action[6] > 0.5 else 0.0
        mujoco.mj_step(self.model, d, nstep=FRAME_SKIP)
        self.steps += 1
        return self.obs()

    def lifted(self):
        return self.data.body("beaker").xpos[2] - self.z0 > LIFT_HEIGHT

    def render(self):
        self.renderer.update_scene(self.data, camera="front")
        return self.renderer.render()


def save_demos(path, demos):
    """demos: list of dicts with 'obs' (T,16) and 'act' (T,7)."""
    lengths = np.array([len(x["obs"]) for x in demos])
    np.savez_compressed(
        path,
        obs=np.concatenate([x["obs"] for x in demos]),
        act=np.concatenate([x["act"] for x in demos]),
        lengths=lengths,
    )


def load_demos(path):
    f = np.load(path)
    demos, start = [], 0
    for n in f["lengths"]:
        demos.append({"obs": f["obs"][start:start + n], "act": f["act"][start:start + n]})
        start += n
    return demos
