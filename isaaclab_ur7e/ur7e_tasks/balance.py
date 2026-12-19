"""Lab balance with a display that really shows the measured weight.

Sizes from the KERN EMB 500-1 datasheet: housing 170 x 244 x 39 mm, weighing plate 150 mm, display 58 x 18 mm with
15 mm high digits, 500 g in steps of 0.1 g, about 3 s until the value is stable, 0.55 kg. The datasheet has no drawing, so where
exactly the plate and the display sit and the tilt of the display are my estimate.

The balance shows the mass of everything that stands on it. First I used the contact force on the plate, but with beads in the beaker
the simulator reports a force that is up to 23 g off, and more solver iterations didn't fix it. So the contact only tells what stands on
the plate, and the masses are added up. The display is made of 7 bars per digit that are switched on and off.

Body frame: origin in the middle of the bottom, the display is at -x (towards the robot), digits go from +y to -y.
"""
import math

import torch
from pxr import Gf, UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.sim import schemas
from isaaclab.sim.utils import bind_physics_material, bind_visual_material, clone, create_prim, get_current_stage
from isaaclab.utils.math import quat_apply

from . import pour_mdp

DEPTH, WIDTH, HEIGHT = 0.244, 0.170, 0.039
HOUSING = 0.030           # height of the housing, the plate is on top of it
PLATE_R = 0.075
PLATE = (0.040, 0.0, HEIGHT)  # middle of the plate, top side
MASS = 0.55
MAX_G, STEP_G, SETTLE_S = 500.0, 0.1, 3.0

TILT = math.radians(10)   # of the display towards the robot
SCREEN = (-0.083, 0.0, 0.0335)  # middle of the display surface
SCREEN_W, SCREEN_H = 0.058, 0.018
DIGITS, DIGIT_H, DIGIT_W, PITCH, BAR = 4, 0.015, 0.0078, 0.0112, 0.0018  # 888.8
NUMBER_W = 0.047          # the part of the display with the digits, the rest shows the unit

# bars of one digit: name -> (across, up) in half digits and whether it is horizontal
BARS = {"a": (0, 1, True), "b": (1, 0.5, False), "c": (1, -0.5, False), "d": (0, -1, True),
        "e": (-1, -0.5, False), "f": (-1, 0.5, False), "g": (0, 0, True)}
ON = {"0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd", "6": "afgedc", "7": "abc",
      "8": "abcdefg", "9": "abcdfg", "-": "g", " ": ""}

# columns of the display frame in the body frame: text direction, text up, out of the display
TEXT = (0.0, -1.0, 0.0)
UP = (math.cos(TILT), 0.0, math.sin(TILT))
NORMAL = (-math.sin(TILT), 0.0, math.cos(TILT))


def on_screen(right, up, out=0.0):
    """Point on the display in the body frame, m from its middle."""
    return tuple(s + right * t + up * u + out * n for s, t, u, n in zip(SCREEN, TEXT, UP, NORMAL))


def digit_x(i):
    """Middle of digit i, measured from the middle of the display."""
    return -SCREEN_W / 2 + 0.0065 + i * PITCH


def solid(path, ring, levels, middle=(0.0, 0.0, 0.0)):
    """Closed shape from an outline (x, y). levels: (height, how far the outline is pulled in) from the bottom to the top."""
    n, points, counts, index = len(ring), [], [], []
    for z, inset in levels:
        for x, y in ring:
            r = math.hypot(x, y)
            points.append(Gf.Vec3f(middle[0] + x * (1 - inset / r), middle[1] + y * (1 - inset / r), z))
    for k in range(len(levels) - 1):
        for i in range(n):
            j = (i + 1) % n
            counts.append(4)
            index += [k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i]
    top = (len(levels) - 1) * n
    counts += [n, n]
    index += [*range(n - 1, -1, -1), *range(top, top + n)]
    mesh = UsdGeom.Mesh.Define(get_current_stage(), path)
    mesh.CreatePointsAttr(points)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(index)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)


def rounded_box(path, depth, width, bottom, top, radius=0.014):
    ring = []
    for cx, cy, start in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
        for k in range(9):
            a = math.radians(start + 90 * k / 8)
            ring.append((cx * (depth / 2 - radius) + radius * math.cos(a), cy * (width / 2 - radius) + radius * math.sin(a)))
    solid(path, ring, [(bottom, 0.003), (bottom + 0.004, 0.0), (top - 0.004, 0.0), (top - 0.001, 0.0015), (top, 0.004)])


@clone
def spawn_balance(prim_path, cfg, translation=None, orientation=None, **kwargs):
    create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    tilt = (math.cos(-TILT / 2), 0.0, math.sin(-TILT / 2), 0.0)
    looks = {"housing": ((0.80, 0.81, 0.80), 0.5), "dark": ((0.05, 0.06, 0.08), 0.4), "plate": ((0.62, 0.64, 0.66), 0.35),
             "lcd": ((0.52, 0.60, 0.50), 0.6), "bar": ((0.02, 0.025, 0.02), 0.8), "key": ((0.22, 0.30, 0.42), 0.6)}
    for name, (color, rough) in looks.items():
        look = sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=rough)
        look.func(f"{prim_path}/look_{name}", look)

    def box(name, size, pos, look, rot=None, collision=False):
        path = f"{prim_path}/{name}"
        create_prim(path, "Cube", translation=pos, orientation=rot, scale=size, attributes={"size": 1.0})
        bind_visual_material(path, f"{prim_path}/look_{look}")
        if collision:
            schemas.define_collision_properties(path, cfg.collision_props)
            bind_physics_material(path, prim_path + "/material")
        return path

    cfg.physics_material.func(prim_path + "/material", cfg.physics_material)
    rounded_box(f"{prim_path}/housing", DEPTH, WIDTH, 0.004, HOUSING)
    bind_visual_material(f"{prim_path}/housing", f"{prim_path}/look_housing")
    for i, (x, y) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1))):
        box(f"foot_{i}", (0.02, 0.02, 0.004), (x * (DEPTH / 2 - 0.025), y * (WIDTH / 2 - 0.025), 0.002), "dark")
    box("collider", (DEPTH, WIDTH, HOUSING), (0.0, 0.0, HOUSING / 2), "housing", collision=True)
    UsdGeom.Imageable(get_current_stage().GetPrimAtPath(f"{prim_path}/collider")).MakeInvisible()
    path = prim_path + "/plate"
    create_prim(path, "Cylinder", translation=(PLATE[0], PLATE[1], (HOUSING + HEIGHT) / 2), attributes={"radius": PLATE_R, "height": HEIGHT - HOUSING})
    schemas.define_collision_properties(path, cfg.collision_props)
    bind_physics_material(path, prim_path + "/material")
    UsdGeom.Imageable(get_current_stage().GetPrimAtPath(path)).MakeInvisible()  # looks like a 12-sided plate
    ring = [(PLATE_R * math.cos(a), PLATE_R * math.sin(a)) for a in (2 * math.pi * i / 96 for i in range(96))]
    solid(f"{prim_path}/plate_look", ring, [(HOUSING + 0.001, 0.004), (HEIGHT - 0.0012, 0.0), (HEIGHT, 0.0012)], PLATE)
    bind_visual_material(f"{prim_path}/plate_look", f"{prim_path}/look_plate")

    box("panel", (0.050, 0.150, 0.010), on_screen(0.0, -0.006, -0.0062), "dark", tilt)
    box("lcd", (SCREEN_H + 0.003, SCREEN_W + 0.003, 0.001), on_screen(0.0, 0.0, -0.0007), "lcd", tilt)
    for i, y in enumerate((-0.054, -0.040, 0.040, 0.054)):
        box(f"key_{i}", (0.010, 0.011, 0.002), on_screen(y, -0.004, -0.0005), "key", tilt)

    def bar(name, right, up, flat, scale=1.0):
        long, thick = (DIGIT_W - BAR * 0.6) * scale, BAR * scale
        tall = (DIGIT_H / 2 - BAR * 0.8) * scale
        box(name, (thick, long, 0.0004) if flat else (tall, thick, 0.0004), on_screen(right, up, 0.0002), "bar", tilt)

    hw, hh = DIGIT_W / 2 - BAR / 2, DIGIT_H / 2 - BAR / 2
    for i in range(DIGITS):
        for name, (across, up, flat) in BARS.items():
            bar(f"digit_{i}_{name}", digit_x(i) + across * hw, up * hh, flat)
    point = digit_x(DIGITS - 2) + PITCH / 2
    box("point", (BAR, BAR, 0.0004), on_screen(point, -hh, 0.0002), "bar", tilt)
    for name in "abcdfg":  # unit: a small g
        across, up, flat = BARS[name]
        bar(f"unit_{name}", digit_x(DIGITS) + 0.0005 + across * hw * 0.6, -hh * 0.4 + up * hh * 0.6, flat, 0.6)

    schemas.define_mass_properties(prim_path, cfg.mass_props)
    schemas.define_rigid_body_properties(prim_path, cfg.rigid_props)
    schemas.activate_contact_sensors(prim_path)
    return get_current_stage().GetPrimAtPath(prim_path)


def balance_cfg(pos=(0.60, -0.20, 0.001)):
    spawn = sim_utils.CuboidCfg(
        size=(DEPTH, WIDTH, HEIGHT), func=spawn_balance,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(solver_position_iteration_count=16, solver_velocity_iteration_count=1, max_depenetration_velocity=1.0),
        mass_props=sim_utils.MassPropertiesCfg(mass=MASS),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8),  # rubber feet
    )
    return RigidObjectCfg(prim_path="{ENV_REGEX_NS}/Balance", init_state=RigidObjectCfg.InitialStateCfg(pos=pos), spawn=spawn)


def point_w(env, local, name="balance"):
    """Point of the balance (body frame) in the world."""
    data = env.scene[name].data
    return data.root_pos_w + quat_apply(data.root_quat_w, data.root_pos_w.new_tensor(local).expand(env.num_envs, 3))


def direction_w(env, local, name="balance"):
    quat = env.scene[name].data.root_quat_w
    return quat_apply(quat, quat.new_tensor(local).expand(env.num_envs, 3))


class Display:
    """Weighs what stands on the balance and writes the value on the display of one env."""

    def __init__(self, env, env_id=0, sensor="balance_contact"):
        self.env, self.id, self.sensor = env, env_id, sensor
        stage = get_current_stage()
        root = f"/World/envs/env_{env_id}/Balance/"
        self.bars = {(i, b): UsdGeom.Imageable(stage.GetPrimAtPath(f"{root}digit_{i}_{b}")) for i in range(DIGITS) for b in BARS}
        self.grams, self.text = None, None
        view = env.scene["beads"].root_physx_view
        self.bead_grams = view.get_masses().flatten()[0].item() * 1000
        self.since = {}  # updates since the last contact

    def force_grams(self):
        """What the simulator says about the force on the balance. Only for comparing, see the top of this file."""
        force = self.env.scene[self.sensor].data.force_matrix_w[self.id]  # (1, filters, 3)
        return -force[..., 2].nan_to_num().sum().item() / 9.81 * 1000

    def load_grams(self):
        """Mass of the beakers and beads on the balance. A bead in a beaker counts when the beaker stands on the balance."""
        touch = (self.env.scene[self.sensor].data.force_matrix_w[self.id].nan_to_num().norm(dim=-1) > 0.005).flatten().tolist()
        on = []  # the order is the one of the sensor: receiver, object, beads
        for i, t in enumerate(touch):
            self.since[i] = 0 if t else self.since.get(i, 99) + 1
            on.append(self.since[i] < 5)  # the contact flickers for single steps
        beads = torch.tensor(on[2:], device=self.env.device)
        total = 0.0
        for name, stands in zip(("receiver", "object"), on[:2]):
            if stands:
                total += self.env.scene[name].root_physx_view.get_masses()[self.id].item() * 1000
                beads = beads | pour_mdp.inside(self.env, name)[self.id]
        return total + beads.sum().item() * self.bead_grams

    def update(self, dt):
        now = self.load_grams()
        # slow filter: after SETTLE_S the rest of a jump is below 0.1 g
        k = 1.0 - math.exp(-dt * 8.0 / SETTLE_S)
        self.grams = now if self.grams is None else self.grams + k * (now - self.grams)
        shown = min(max(round(self.grams / STEP_G) * STEP_G, 0.0), MAX_G)
        self.show(f"{shown:.1f}")

    def show(self, text):
        if text == self.text:
            return
        self.text = text
        cells = text.replace(".", "").rjust(DIGITS)[-DIGITS:]
        for (i, b), prim in self.bars.items():
            prim.GetVisibilityAttr().Set(UsdGeom.Tokens.inherited if b in ON[cells[i]] else UsdGeom.Tokens.invisible)
