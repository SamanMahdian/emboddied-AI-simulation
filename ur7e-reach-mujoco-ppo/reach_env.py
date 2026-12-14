"""Gymnasium reach task for the UR7e in MuJoCo.

The TCP (between the gripper fingers) has to reach a random point above the
table while the tool keeps pointing down. Actions are small joint position
changes, like a jog on the teach pendant.
"""
import os

import gymnasium as gym
import mujoco
import numpy as np

SCENE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ur7e-mujoco-scene", "models", "scene.xml")

TARGET_LOW = np.array([0.30, -0.30, 0.10])
TARGET_HIGH = np.array([0.65, 0.30, 0.40])
SUCCESS_DIST = 0.02     # 2 cm
ACTION_SCALE = 0.05     # rad per control step, max
FRAME_SKIP = 25         # 0.002 s * 25 = 20 Hz control
EPISODE_STEPS = 100     # 5 s


def load_model():
    spec = mujoco.MjSpec.from_file(SCENE)
    spec.delete(spec.body("beaker"))  # not needed for reaching
    spec.worldbody.add_site(name="goal", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.015, 0, 0],
                            rgba=[0.9, 0.2, 0.2, 0.8], pos=[0.5, 0, 0.3])
    return spec.compile()


class UR7eReachEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, render_mode=None):
        self.model = load_model()
        self.data = mujoco.MjData(self.model)
        self.tcp = self.model.site("gripper_grip_site").id
        self.goal_site = self.model.site("goal").id
        self.render_mode = render_mode
        self.renderer = None

        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.home_q = self.data.qpos[:6].copy()
        self.q_low = self.model.jnt_range[:6, 0]
        self.q_high = self.model.jnt_range[:6, 1]

        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(21,), dtype=np.float32)
        self.goal = np.zeros(3)
        self.steps = 0

    def _tool_down_error(self):
        # angle between tool z axis and world -z
        z = self.data.site_xmat[self.tcp].reshape(3, 3)[:, 2]
        return np.arccos(np.clip(-z[2], -1.0, 1.0))

    def _obs(self):
        tcp = self.data.site_xpos[self.tcp]
        return np.concatenate([
            self.data.qpos[:6] - self.home_q,
            self.data.qvel[:6] * 0.1,
            tcp,
            self.goal,
            self.goal - tcp,
        ]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        # start a bit away from home so the policy doesn't overfit to one pose
        self.data.qpos[:6] += self.np_random.uniform(-0.1, 0.1, size=6)
        self.data.ctrl[:6] = self.data.qpos[:6]
        self.goal = self.np_random.uniform(TARGET_LOW, TARGET_HIGH)
        self.model.site_pos[self.goal_site] = self.goal
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        return self._obs(), {}

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        target_q = np.clip(self.data.ctrl[:6] + ACTION_SCALE * action, self.q_low, self.q_high)
        self.data.ctrl[:6] = target_q
        mujoco.mj_step(self.model, self.data, nstep=FRAME_SKIP)
        self.steps += 1

        dist = np.linalg.norm(self.goal - self.data.site_xpos[self.tcp])
        tilt = self._tool_down_error()
        reward = -dist - 0.1 * tilt - 0.01 * np.sum(np.square(action))
        if dist < SUCCESS_DIST:
            reward += 0.5

        truncated = self.steps >= EPISODE_STEPS
        info = {"distance": dist, "tilt_deg": np.degrees(tilt), "is_success": dist < SUCCESS_DIST}
        return self._obs(), float(reward), False, truncated, info

    def render(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, 360, 480)
        self.renderer.update_scene(self.data, camera="front")
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
