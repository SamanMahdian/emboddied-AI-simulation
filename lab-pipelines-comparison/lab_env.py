"""Shared scene and task for both pipelines.

Task: "put the <color> beaker on the target spot". Beakers start at random
spots on the table, the target spot is a known place (like a rack position
in a lab). Every pipeline gets the same robot, the same camera and the same
motion primitives, only the decision making differs.

Test conditions:
    nominal       one blue beaker
    distractors   blue beaker + 3 other colors
    new_size      one smaller blue beaker (50 mm wide, 80 mm tall)
    new_color     "red" is the target, with distractors
"""
import os
import sys
import time

import mujoco
import numpy as np

SCENE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ur7e-mujoco-scene")
sys.path.append(SCENE_DIR)
import ik  # noqa: E402

COLORS = {  # rgba
    "blue": [0.15, 0.35, 0.85, 1],
    "red": [0.85, 0.15, 0.15, 1],
    "orange": [0.95, 0.55, 0.1, 1],
    "purple": [0.55, 0.2, 0.7, 1],
}
CONDITIONS = {
    #               target   beakers in the scene               radius  height
    "nominal":     ("blue", ["blue"],                            0.035, 0.095),
    "distractors": ("blue", ["blue", "red", "orange", "purple"], 0.035, 0.095),
    "new_size":    ("blue", ["blue"],                            0.025, 0.080),
    "new_color":   ("red",  ["blue", "red", "orange", "purple"], 0.035, 0.095),
}
SPAWN_LOW, SPAWN_HIGH = np.array([0.38, -0.08]), np.array([0.62, 0.28])
TARGET_LOW, TARGET_HIGH = np.array([0.40, -0.30]), np.array([0.60, -0.18])
MIN_SPACING = 0.11
PARK_Q = [0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]   # arm behind the robot, out of the camera view
HOME_Q = [3.1416, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]  # tool down above the table
GRIPPER_CLOSED = 0.7
CAM_W, CAM_H = 640, 480


def build_model(condition):
    _, names, radius, height = CONDITIONS[condition]
    spec = mujoco.MjSpec.from_file(os.path.join(SCENE_DIR, "models", "scene.xml"))
    spec.delete(spec.body("beaker"))
    for name in names:
        body = spec.worldbody.add_body(name=f"beaker_{name}", pos=[0.5, 0, height / 2])
        body.add_freejoint(name=f"beaker_{name}")
        body.add_geom(name=f"beaker_{name}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[radius, height / 2, 0],
                      rgba=COLORS[name], mass=0.1, friction=[0.8, 0.01, 0.001])
    # overhead RGB-D camera, 1 m above the table, looking straight down
    spec.worldbody.add_camera(name="overhead", pos=[0.5, 0.0, 1.0], fovy=50,
                              xyaxes=[0, -1, 0, 1, 0, 0])
    spec.visual.global_.offwidth = CAM_W
    spec.visual.global_.offheight = CAM_H
    return spec.compile()


class LabEnv:
    def __init__(self, condition="nominal"):
        self.condition = condition
        self.target_color, self.colors, self.radius, self.height = CONDITIONS[condition]
        self.model = build_model(condition)
        self.data = mujoco.MjData(self.model)
        self.tcp = self.model.site(ik.TCP).id
        self.renderer = None
        self.frames = None  # set to a list to record a video
        self.sim_time = 0.0
        self.n_steps = 0

    # ---------- episode ----------

    def reset(self, rng):
        m, d = self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, 0)
        d.qpos[:6] = PARK_Q
        d.ctrl[:6] = PARK_Q
        d.ctrl[6] = 0.0
        spots = []
        while len(spots) < len(self.colors):
            p = rng.uniform(SPAWN_LOW, SPAWN_HIGH)
            if all(np.linalg.norm(p - q) > MIN_SPACING for q in spots):
                spots.append(p)
        for name, p in zip(self.colors, spots):
            adr = m.joint(f"beaker_{name}").qposadr[0]
            d.qpos[adr:adr + 7] = [p[0], p[1], self.height / 2 + 0.001, 1, 0, 0, 0]
        self.goal = np.append(rng.uniform(TARGET_LOW, TARGET_HIGH), 0.0)
        m.site_pos[m.site("target").id] = self.goal + [0, 0, 0.001]
        mujoco.mj_forward(m, d)
        self.step(0.3)  # let things settle
        self.sim_time = 0.0
        self.start = {n: self.beaker_pos(n).copy() for n in self.colors}
        return self.instruction()

    def instruction(self):
        return f"put the {self.target_color} beaker on the target spot"

    # ---------- robot primitives (same for every pipeline) ----------

    def step(self, seconds):
        n = int(seconds / self.model.opt.timestep)
        for i in range(n):
            mujoco.mj_step(self.model, self.data)
            self.n_steps += 1
            if self.frames is not None and self.n_steps % 50 == 0:
                self.frames.append(self.render_rgb("front", 360, 480))
        self.sim_time += seconds

    def tool_rotation(self, yaw=0.0):
        """Gripper pointing down, rotated by yaw around the vertical axis."""
        c, s = np.cos(yaw), np.sin(yaw)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        down = np.diag([1.0, -1.0, -1.0])  # TCP frame at home pose, fingers close along world x
        return Rz @ down

    def move_to(self, pos, yaw=0.0, seconds=1.0):
        """Smooth joint space move to an IK solution. Returns False if IK can't reach it."""
        m, d = self.model, self.data
        q_start = d.ctrl[:6].copy()
        q_goal = ik.solve(m, d.qpos[:6], np.asarray(pos, float), self.tool_rotation(yaw))
        # check the IK result
        check = mujoco.MjData(m)
        check.qpos[:6] = q_goal
        mujoco.mj_kinematics(m, check)
        if np.linalg.norm(check.site_xpos[self.tcp] - pos) > 0.01:
            return False
        n = int(seconds / m.opt.timestep)
        for i in range(n):
            s = min(1.0, i / (0.7 * n))
            s = 3 * s**2 - 2 * s**3
            d.ctrl[:6] = q_start + s * (q_goal - q_start)
            mujoco.mj_step(m, d)
            self.n_steps += 1
            if self.frames is not None and self.n_steps % 50 == 0:
                self.frames.append(self.render_rgb("front", 360, 480))
        self.sim_time += seconds
        return True

    def move_joints(self, q, seconds=1.5):
        m, d = self.model, self.data
        q_start = d.ctrl[:6].copy()
        n = int(seconds / m.opt.timestep)
        for i in range(n):
            s = min(1.0, i / (0.7 * n))
            s = 3 * s**2 - 2 * s**3
            d.ctrl[:6] = q_start + s * (np.asarray(q) - q_start)
            mujoco.mj_step(m, d)
            self.n_steps += 1
            if self.frames is not None and self.n_steps % 50 == 0:
                self.frames.append(self.render_rgb("front", 360, 480))
        self.sim_time += seconds

    def gripper(self, close, seconds=0.8):
        self.data.ctrl[6] = GRIPPER_CLOSED if close else 0.0
        self.step(seconds)

    def gripper_opening(self):
        return self.data.qpos[self.model.joint("gripper_finger_joint").qposadr[0]]

    def tcp_pos(self):
        return self.data.site_xpos[self.tcp].copy()

    # ---------- camera ----------

    def _renderer(self, h, w):
        if self.renderer is None or self.renderer.height != h or self.renderer.width != w:
            self.renderer = mujoco.Renderer(self.model, h, w)
        return self.renderer

    def render_rgb(self, camera="overhead", h=CAM_H, w=CAM_W):
        r = self._renderer(h, w)
        r.update_scene(self.data, camera=camera)
        return r.render()

    def render_depth(self, camera="overhead"):
        r = self._renderer(CAM_H, CAM_W)
        r.enable_depth_rendering()
        r.update_scene(self.data, camera=camera)
        depth = r.render()
        r.disable_depth_rendering()
        return depth

    def camera_intrinsics_extrinsics(self, camera="overhead"):
        cam = self.model.camera(camera)
        fy = 0.5 * CAM_H / np.tan(np.radians(cam.fovy[0]) / 2)
        K = np.array([[fy, 0, CAM_W / 2], [0, fy, CAM_H / 2], [0, 0, 1]])
        pos = self.data.cam_xpos[cam.id].copy()
        rot = self.data.cam_xmat[cam.id].reshape(3, 3).copy()  # columns: camera x, y, z in world
        return K, pos, rot

    # ---------- ground truth (only for scoring, pipelines don't use it) ----------

    def beaker_pos(self, color):
        return self.data.body(f"beaker_{color}").xpos

    def beaker_upright(self, color):
        return self.data.body(f"beaker_{color}").xmat.reshape(3, 3)[2, 2]

    def result(self):
        t = self.target_color
        p = self.beaker_pos(t)
        err = np.linalg.norm(p[:2] - self.goal[:2])
        on_table = abs(p[2] - self.height / 2) < 0.01
        upright = self.beaker_upright(t) > 0.95
        released = self.gripper_opening() < 0.2
        others_ok = all(self.beaker_upright(c) > 0.95 for c in self.colors if c != t)
        others_moved = max([np.linalg.norm(self.beaker_pos(c)[:2] - self.start[c][:2]) for c in self.colors if c != t] or [0])
        success = err < 0.02 and on_table and upright and released and others_ok
        if success:
            failure = ""
        elif np.linalg.norm(p[:2] - self.start[t][:2]) < 0.02:
            failure = "not picked"
        elif not upright:
            failure = "tipped over"
        elif not others_ok:
            failure = "knocked a distractor"
        elif err >= 0.02:
            failure = "placed off target"
        else:
            failure = "other"
        return {"success": success, "place_err_mm": err * 1000, "failure": failure,
                "sim_time_s": self.sim_time, "distractor_moved_mm": others_moved * 1000}
