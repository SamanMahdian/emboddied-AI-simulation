"""Task scenes and a small motion layer, shared by both robots.

Tasks:
    lift     pick up a 40 mm cube, hold it 15 cm above the table
    push     push a 50 mm cube 15 cm to a target with the closed gripper
    stack    put a 40 mm cube on top of a 50 mm cube
    drawer   pull a drawer open by at least 12 cm, gripping its handle
    bin      drop a 40 mm cube into a bin

Every reset randomizes the object positions. Success is checked from the
simulator state at the end of the episode (see Env.success).
"""
import mujoco
import numpy as np

from robots import ROBOTS

TASKS = ["lift", "push", "stack", "drawer", "bin"]
DT = 0.02  # motion layer step (50 Hz), the physics runs at 500 Hz
RED, BLUE, WOOD = [0.85, 0.2, 0.2, 1], [0.2, 0.4, 0.85, 1], [0.72, 0.58, 0.42, 1]


def add_cube(spec, name, half, rgba, mass=0.05):
    body = spec.worldbody.add_body(name=name, pos=[0.5, 0, half])
    body.add_freejoint(name=name)
    body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=[half] * 3, rgba=rgba, mass=mass,
                  friction=[1.0, 0.01, 0.001])


def add_drawer(spec):
    """Cabinet with one drawer that slides towards the robot (-x).

    The cabinet shell is visual only; the slide joint keeps the drawer in it.
    The drawer box floats 1 cm above the table so it never rubs on it.
    """
    cab = spec.worldbody.add_body(name="cabinet", pos=[0.62, 0, 0])
    vis = dict(contype=0, conaffinity=0, rgba=WOOD)
    for pos, size in [([0.1, 0, 0.145], [0.1, 0.14, 0.005]),        # top
                      ([0.1, 0.135, 0.075], [0.1, 0.005, 0.075]),   # sides
                      ([0.1, -0.135, 0.075], [0.1, 0.005, 0.075]),
                      ([0.2, 0, 0.075], [0.005, 0.14, 0.075])]:     # back
        cab.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, **vis)
    drawer = cab.add_body(name="drawer", pos=[0, 0, 0])
    drawer.add_joint(name="drawer", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[-1, 0, 0], range=[0, 0.18],
                     damping=5, frictionloss=0.5)
    light = [0.82, 0.7, 0.55, 1]
    for pos, size in [([0.1, 0, 0.015], [0.095, 0.125, 0.005]),      # bottom
                      ([0.0, 0, 0.065], [0.005, 0.13, 0.055]),       # front panel
                      ([0.1, 0.12, 0.05], [0.095, 0.005, 0.035]),
                      ([0.1, -0.12, 0.05], [0.095, 0.005, 0.035]),
                      ([0.19, 0, 0.05], [0.005, 0.125, 0.035])]:
        drawer.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=light, mass=0.2)
    # handle bar along y, 50 mm in front of the panel
    drawer.add_geom(name="handle", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.05, 0, 0.07], size=[0.008, 0.06, 0.008],
                    rgba=[0.3, 0.3, 0.32, 1], mass=0.05, friction=[1.2, 0.01, 0.001])
    for y in (-0.05, 0.05):
        drawer.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[-0.025, y, 0.07], size=[0.025, 0.006, 0.006],
                        rgba=[0.3, 0.3, 0.32, 1], mass=0.01)


def add_bin(spec):
    b = spec.worldbody.add_body(name="bin", pos=[0.5, -0.25, 0])
    inner, wall, h = 0.07, 0.005, 0.03  # 140 x 140 mm inside, 60 mm tall
    grey = [0.45, 0.5, 0.55, 1]
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0, 0, 0.0025], size=[inner + wall, inner + wall, 0.0025], rgba=grey)
    for pos, size in [([inner + wall / 2, 0, h], [wall / 2, inner + wall, h]),
                      ([-inner - wall / 2, 0, h], [wall / 2, inner + wall, h]),
                      ([0, inner + wall / 2, h], [inner, wall / 2, h]),
                      ([0, -inner - wall / 2, h], [inner, wall / 2, h])]:
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=size, rgba=grey)


def build_model(robot, task):
    spec = mujoco.MjSpec.from_file(robot.scene)
    spec.delete(spec.body("beaker"))
    spec.delete(spec.site("target"))
    spec.worldbody.add_site(name="goal", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.03, 0.001, 0],
                            rgba=[0.2, 0.7, 0.3, 0.6 if task == "push" else 0], pos=[0.5, 0, 0.001])
    if task in ("lift", "bin"):
        add_cube(spec, "cube", 0.02, RED)
    if task == "push":
        add_cube(spec, "cube", 0.025, BLUE, mass=0.1)
    if task == "stack":
        add_cube(spec, "cube", 0.02, RED)
        add_cube(spec, "block", 0.025, BLUE, mass=0.1)
    if task == "drawer":
        add_drawer(spec)
    if task == "bin":
        add_bin(spec)
    return spec.compile()


class Env:
    def __init__(self, robot="ur7e", task="lift", noise_mm=0.0):
        self.robot = ROBOTS[robot]
        self.noise_mm = noise_mm
        self.task = task
        self.model = build_model(self.robot, task)
        self.data = mujoco.MjData(self.model)
        self.tcp = self.model.site(self.robot.tcp).id
        self.frames = None
        self.renderer = None

    # ---------------- episode ----------------

    def _place_free(self, name, xy, z):
        adr = self.model.joint(name).qposadr[0]
        self.data.qpos[adr:adr + 7] = [xy[0], xy[1], z, 1, 0, 0, 0]

    def reset(self, rng):
        m, d, r = self.model, self.data, self.robot
        mujoco.mj_resetData(m, d)
        d.qpos[:r.n] = r.home
        d.ctrl[:r.n] = r.home
        d.ctrl[r.grip_ctrl] = r.grip_open
        if r.name == "panda":
            d.qpos[7:9] = 0.04
        self.info = {}
        self.rng = rng
        self.sensed = {}
        if self.task in ("lift", "bin"):
            self._place_free("cube", rng.uniform([0.4, -0.05], [0.6, 0.25]), 0.0205)
        if self.task == "bin":
            m.body("bin").pos = [rng.uniform(0.42, 0.58), rng.uniform(-0.28, -0.2), 0]
        if self.task == "stack":
            while True:
                a, b = rng.uniform([0.4, -0.2], [0.6, 0.2], size=(2, 2))
                if np.linalg.norm(a - b) > 0.12:
                    break
            self._place_free("cube", a, 0.0205)
            self._place_free("block", b, 0.0255)
        if self.task == "push":
            while True:
                start = rng.uniform([0.4, -0.2], [0.6, 0.2])
                ang = rng.uniform(-np.pi, np.pi)
                goal = start + 0.15 * np.array([np.cos(ang), np.sin(ang)])
                if np.all(goal >= [0.38, -0.25]) and np.all(goal <= [0.62, 0.25]):
                    break
            self._place_free("cube", start, 0.0255)
            self.info["goal"] = goal
            m.site("goal").pos = [goal[0], goal[1], 0.001]
        if self.task == "drawer":
            m.body("cabinet").pos = [rng.uniform(0.6, 0.66), rng.uniform(-0.15, 0.15), 0]
        mujoco.mj_forward(m, d)
        self.sim_time = 0.0
        self.n_steps = 0
        self.step(0.3)
        self.sim_time = 0.0

    # ---------------- motion layer ----------------

    def _physics(self, n):
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
            self.n_steps += 1
            if self.frames is not None and self.n_steps % 50 == 0:
                self.frames.append(self.render())
        self.sim_time += n * self.model.opt.timestep

    def step(self, seconds):
        self._physics(int(round(seconds / self.model.opt.timestep)))

    def tcp_pos(self):
        return self.data.site_xpos[self.tcp].copy()

    def move_to(self, pos, yaw=0.0, speed=0.25):
        """Straight TCP line to pos (tool down), with a smooth speed profile.

        IK is solved every 20 ms along the line, warm started from the last
        solution, so pushing and pulling move in straight lines. Returns the
        final TCP error in m.
        """
        r, m, d = self.robot, self.model, self.data
        start, pos = self.tcp_pos(), np.asarray(pos, float)
        rot = r.tool_rotation(yaw)
        dist = np.linalg.norm(pos - start)
        steps = max(10, int(dist / speed / DT))
        q = d.ctrl[:r.n].copy()
        per = int(round(DT / m.opt.timestep))
        for i in range(1, steps + 1):
            s = i / steps
            s = 3 * s**2 - 2 * s**3
            q = r.ik(m, q, start + s * (pos - start), rot, iters=20)
            d.ctrl[:r.n] = q
            self._physics(per)
        self.step(0.2)  # let the PD controller settle
        return np.linalg.norm(self.tcp_pos() - pos)

    def gripper(self, value, seconds=0.6):
        r = self.robot
        self.data.ctrl[r.grip_ctrl] = {"open": r.grip_open, "closed": r.grip_closed, "half": r.grip_half}[value]
        self.step(seconds)

    def body_pos(self, name):
        return self.data.body(name).xpos.copy()

    def sense(self, name, geom=False):
        """Object position as a perception system would report it: the true
        position plus a fixed xy error per object and episode (noise_mm, in a
        random direction). The experts only use this, never body_pos."""
        if name not in self.sensed:
            p = (self.data.geom(name) if geom else self.data.body(name)).xpos.copy()
            ang = self.rng.uniform(0, 2 * np.pi)
            p[:2] += self.noise_mm / 1000 * np.array([np.cos(ang), np.sin(ang)])
            self.sensed[name] = p
        return self.sensed[name].copy()

    def upright(self, name):
        return self.data.body(name).xmat.reshape(3, 3)[2, 2] > 0.95

    # ---------------- success ----------------

    def success(self):
        d = self.data
        if self.task == "lift":
            return bool(self.body_pos("cube")[2] > 0.12)
        if self.task == "push":
            err = np.linalg.norm(self.body_pos("cube")[:2] - self.info["goal"])
            self.info["err_mm"] = err * 1000
            return bool(err < 0.025)
        if self.task == "stack":
            top, base = self.body_pos("cube"), self.body_pos("block")
            self.info["err_mm"] = np.linalg.norm(top[:2] - base[:2]) * 1000
            return bool(np.linalg.norm(top[:2] - base[:2]) < 0.015 and abs(top[2] - 0.07) < 0.01
                        and self.upright("cube") and self.upright("block"))
        if self.task == "drawer":
            self.info["open_mm"] = d.joint("drawer").qpos[0] * 1000
            return bool(d.joint("drawer").qpos[0] > 0.12)
        if self.task == "bin":
            c, b = self.body_pos("cube"), self.model.body("bin").pos
            return bool(np.all(np.abs(c[:2] - b[:2]) < 0.07) and c[2] < 0.06)

    # ---------------- render ----------------

    def render(self, h=360, w=480, camera="front"):
        if self.renderer is None:
            self.model.vis.global_.offwidth = max(self.model.vis.global_.offwidth, w)
            self.renderer = mujoco.Renderer(self.model, h, w)
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render()
