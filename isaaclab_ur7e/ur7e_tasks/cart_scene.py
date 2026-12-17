"""UR7e on a mobile cart, with a barrier on the table and two cameras.

The cart is built from simple boxes. I estimated its size from a photo, so measure the real
one before using this for sim-to-real. Camera data is from the manufacturers' pages:
  wrist:  Orbbec Gemini 335L  RGB 94 x 68 deg, depth 90 x 65 deg, 124 x 29 x 36 mm
  stand:  ZED 2i, 2.1 mm lens, 110 x 70 deg, baseline 120 mm, 175 x 30 x 43 mm
The Orbbec model comes from the Isaac Sim asset library. There is no ZED 2i there, so that
one is a box with two lenses.
"""
import math
import os

from pxr import Usd, UsdGeom

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from .scene import BEAKER_CFG, UR7eBeakerSceneCfg

FLOOR = -0.95  # table top is at z = 0

# barrier across the front plate, the beaker starts at y > 0 and the spot is at y < 0
BARRIER_SIZE = (0.50, 0.02, 0.12)
BARRIER_POS = (0.50, 0.0, BARRIER_SIZE[2] / 2 + 0.001)

WHITE, GREY, DARK, BLACK, YELLOW = (0.85, 0.87, 0.88), (0.6, 0.63, 0.64), (0.06, 0.06, 0.07), (0.01, 0.01, 0.01), (0.8, 0.65, 0.05)


# ---------- small helpers ----------

def mat_to_quat(x, y, z):
    """Quaternion (w, x, y, z) of the rotation with these three column vectors."""
    w = math.sqrt(max(0.0, 1 + x[0] + y[1] + z[2])) / 2
    if w > 1e-3:
        return (w, (y[2] - z[1]) / (4 * w), (z[0] - x[2]) / (4 * w), (x[1] - y[0]) / (4 * w))
    qx = math.sqrt(max(0.0, 1 + x[0] - y[1] - z[2])) / 2
    qy = math.copysign(math.sqrt(max(0.0, 1 - x[0] + y[1] - z[2])) / 2, x[1] + y[0])
    qz = math.copysign(math.sqrt(max(0.0, 1 - x[0] - y[1] + z[2])) / 2, x[2] + z[0])
    return (w, qx, qy, qz)


def unit(v):
    n = math.sqrt(sum(c * c for c in v))
    return tuple(c / n for c in v)


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def look_at(eye, target, up=(0.0, 0.0, 1.0)):
    """Camera rotation with x forward and z up (Isaac Lab's "world" convention)."""
    f = unit(tuple(t - e for t, e in zip(target, eye)))
    left = unit(cross(up, f))
    return mat_to_quat(f, left, cross(f, left))


def box(name, size, pos, color, rot=(1.0, 0.0, 0.0, 0.0), collision=False, parent="Cart_"):
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/" + parent + name,
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=rot),
        spawn=sim_utils.CuboidCfg(
            size=size,
            collision_props=sim_utils.CollisionPropertiesCfg() if collision else None,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.5),
        ),
    )


def rod(name, radius, height, pos, color, axis="Z", rot=(1.0, 0.0, 0.0, 0.0)):
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Cart_" + name,
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos, rot=rot),
        spawn=sim_utils.CylinderCfg(
            radius=radius, height=height, axis=axis,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=0.5),
        ),
    )


def camera(path, eye, rot, hfov, width, height, data=("rgb",)):
    aperture = 20.955
    return CameraCfg(
        prim_path="{ENV_REGEX_NS}/" + path,
        offset=CameraCfg.OffsetCfg(pos=eye, rot=rot, convention="world"),
        data_types=list(data), width=width, height=height,
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=aperture / 2 / math.tan(math.radians(hfov / 2)), horizontal_aperture=aperture,
            clipping_range=(0.02, 20.0),
        ),
    )


# ---------- wrist camera ----------
# In the wrist_3 frame z points to the fingertips (TCP at z = 0.175) and the fingers open along x.
# The camera sits next to the gripper on the side away from the arm and looks at the fingertips.
WRIST = "Robot/wrist_3_link/"
ORBBEC_POS = (0.0, -0.085, 0.045)
_f = unit((0.0, 0.085, 0.175 + 0.03 - 0.045))
_out = cross((1.0, 0.0, 0.0), _f)
ORBBEC_ROT = mat_to_quat((1.0, 0.0, 0.0), _f, _out)  # box: x = width, y = viewing direction, z = up
ORBBEC_MODEL_ROT = mat_to_quat((1.0, 0.0, 0.0), tuple(-c for c in _out), _f)  # the model itself looks along z
ORBBEC_LENS = tuple(p - 0.024 * a + 0.002 * b for p, a, b in zip(ORBBEC_POS, (1.0, 0.0, 0.0), _f))
ORBBEC_LENS_ROT = look_at((0.0, 0.0, 0.0), _f, up=_out)
ORBBEC_CENTRE = tuple(p - 0.014 * b for p, b in zip(ORBBEC_POS, _f))

# ---------- ZED 2i on the stand in front of the cart ----------
ZED_POS = (1.35, 0.0, 0.55)
ZED_ROT = look_at(ZED_POS, (0.45, 0.0, 0.05))
_zf = unit((0.45 - 1.35, 0.0, 0.05 - 0.55))


def _zed(forward, left):
    """Point in the ZED body frame, seen from the world."""
    side = cross((0.0, 0.0, 1.0), _zf)
    side = unit(side)
    return tuple(p + forward * f + left * s for p, f, s in zip(ZED_POS, _zf, side))


@configclass
class CartSceneCfg(UR7eBeakerSceneCfg):
    """What the training needs: plates, barrier and the space that the wrist camera takes up."""

    # front plate (replaces the bench) and the two side wings
    table = box("plate", (0.90, 0.70, 0.02), (0.30, 0.0, -0.01), WHITE, collision=True)
    wing_left = box("wing_left", (0.40, 0.45, 0.02), (0.05, 0.575, -0.01), WHITE, collision=True)
    wing_right = box("wing_right", (0.40, 0.45, 0.02), (0.05, -0.575, -0.01), WHITE, collision=True)

    barrier = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Barrier",
        init_state=RigidObjectCfg.InitialStateCfg(pos=BARRIER_POS),
        spawn=sim_utils.CuboidCfg(
            size=BARRIER_SIZE,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            activate_contact_sensors=True,
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.4, 0.08), roughness=0.4),
        ),
    )
    barrier_contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Barrier", history_length=2)

    wrist_camera_body = box(
        "orbbec_body", (0.124, 0.027, 0.029), ORBBEC_CENTRE, BLACK, rot=ORBBEC_ROT, collision=True, parent=WRIST
    )

    def __post_init__(self):
        self.ground.init_state.pos = (0.0, 0.0, FLOOR)


@configclass
class CartCameraSceneCfg(CartSceneCfg):
    """Same scene with the rest of the cart and the cameras. Only for pictures and videos."""

    # cart
    mast = box("mast", (0.16, 0.16, 0.20), (0.0, 0.0, -0.12), WHITE)
    lid = box("lid", (0.50, 0.56, 0.10), (0.0, 0.0, -0.27), DARK)
    body = box("body", (0.50, 0.56, 0.52), (0.0, 0.0, -0.58), WHITE)
    handle = box("handle", (0.03, 0.14, 0.03), (0.265, 0.0, -0.28), BLACK)
    grip_left = rod("grip_left", 0.015, 0.14, (0.74, 0.22, -0.035), BLACK, axis="Y")
    grip_right = rod("grip_right", 0.015, 0.14, (0.74, -0.22, -0.035), BLACK, axis="Y")
    rail = box("rail", (0.02, 0.36, 0.02), (-0.10, 0.0, 0.05), BLACK)
    wheel_fl = rod("wheel_fl", 0.055, 0.035, (0.19, 0.22, FLOOR + 0.055), YELLOW, axis="Y")
    wheel_fr = rod("wheel_fr", 0.055, 0.035, (0.19, -0.22, FLOOR + 0.055), YELLOW, axis="Y")
    wheel_bl = rod("wheel_bl", 0.055, 0.035, (-0.19, 0.22, FLOOR + 0.055), YELLOW, axis="Y")
    wheel_br = rod("wheel_br", 0.055, 0.035, (-0.19, -0.22, FLOOR + 0.055), YELLOW, axis="Y")

    # Orbbec Gemini 335L
    orbbec_model = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/" + WRIST + "orbbec_model",
        init_state=AssetBaseCfg.InitialStateCfg(pos=ORBBEC_POS, rot=ORBBEC_MODEL_ROT),
        spawn=sim_utils.UsdFileCfg(usd_path=f"{ISAAC_NUCLEUS_DIR}/Sensors/Orbbec/Gemini335L/orbbec_gemini_335L.usd"),
    )
    orbbec_bracket = box("orbbec_bracket", (0.03, 0.05, 0.006), (0.0, -0.055, 0.03), GREY, parent=WRIST)
    orbbec = camera(WRIST + "orbbec_rgb", ORBBEC_LENS, ORBBEC_LENS_ROT, 94.0, 1280, 800, ("rgb", "distance_to_image_plane"))

    # ZED 2i on a stand
    stand_pole = rod("stand_pole", 0.014, ZED_POS[2] - FLOOR - 0.03, (1.37, 0.0, (ZED_POS[2] + FLOOR) / 2 - 0.02), DARK)
    stand_foot_1 = box("stand_foot_1", (0.50, 0.04, 0.02), (1.37, 0.0, FLOOR + 0.01), DARK)
    stand_foot_2 = box("stand_foot_2", (0.04, 0.50, 0.02), (1.37, 0.0, FLOOR + 0.01), DARK)
    zed_body = box("zed_body", (0.043, 0.17525, 0.03025), _zed(-0.025, 0.0), GREY, rot=ZED_ROT)
    zed_lens_l = rod("zed_lens_l", 0.011, 0.004, _zed(-0.003, 0.06), BLACK, axis="X", rot=ZED_ROT)
    zed_lens_r = rod("zed_lens_r", 0.011, 0.004, _zed(-0.003, -0.06), BLACK, axis="X", rot=ZED_ROT)
    zed_left = camera("ZED_left", _zed(0.002, 0.06), ZED_ROT, 110.0, 1280, 720, ("rgb", "distance_to_image_plane"))

    # two views from outside, for the videos
    view_front = camera("View_front", (1.30, 1.10, 0.75), look_at((1.30, 1.10, 0.75), (0.35, 0.0, 0.25)), 55.0, 1280, 720)
    view_side = camera("View_side", (1.75, -0.30, 0.35), look_at((1.75, -0.30, 0.35), (0.40, 0.0, 0.27)), 50.0, 1280, 720)
    view_cart = camera("View_cart", (2.6, 2.1, 0.7), look_at((2.6, 2.1, 0.7), (0.5, 0.0, -0.1)), 48.0, 1280, 720)

    def __post_init__(self):
        super().__post_init__()
        self.wrist_camera_body.spawn.visible = False  # the Orbbec model is shown instead
        self.light.spawn.intensity = 900.0


# ---------- 500 ml beaker ----------
# Low form, sizes from 3B Scientific 1025691: 86.5 mm over the rim, 120.5 mm high, 160 g. The glass model comes from
# scripts/build_beaker_usd.py and only exists for the videos, the physics uses a cylinder with the
# diameter of the wall (83.3 mm).
BEAKER_500_HEIGHT = 0.1205
BEAKER_500_CFG = BEAKER_CFG.copy()
BEAKER_500_CFG.spawn.radius = 0.04165
BEAKER_500_CFG.spawn.height = BEAKER_500_HEIGHT
BEAKER_500_CFG.spawn.mass_props.mass = 0.16
BEAKER_500_CFG.init_state.pos = (0.575, 0.24, BEAKER_500_HEIGHT / 2 + 0.001)

# shorter barrier for the grasp from the side: the hand comes in low from behind, so with the long one the
# wrist hit it. The beaker still can't get around it.
SIDE_BARRIER_SIZE = (0.33, BARRIER_SIZE[1], BARRIER_SIZE[2])
SIDE_BARRIER_X = 0.75 - SIDE_BARRIER_SIZE[0] / 2

GLASS_USD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "beaker_500ml.usd")


@configclass
class SideGraspSceneCfg(CartSceneCfg):
    object = BEAKER_500_CFG

    def __post_init__(self):
        super().__post_init__()
        shorten_barrier(self)


def shorten_barrier(scene):
    scene.barrier.spawn.size = SIDE_BARRIER_SIZE
    scene.barrier.init_state.pos = (SIDE_BARRIER_X, 0.0, BARRIER_POS[2])


def hide_collision_shapes(prim):
    """Keeps the shapes for the physics out of the pictures, so only the glass model is shown.

    Every shape gets purpose "guide", which cameras don't draw. Making only the parent invisible had no effect.
    """
    for child in Usd.PrimRange(prim.GetChild("geometry")):
        if child.IsA(UsdGeom.Gprim):
            UsdGeom.Imageable(child).CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdGeom.Imageable(child).MakeInvisible()
    return prim


def spawn_hidden_cylinder(prim_path, cfg, *args, **kwargs):
    return hide_collision_shapes(sim_utils.spawn_cylinder(prim_path, cfg, *args, **kwargs))


@configclass
class SideGraspCameraSceneCfg(CartCameraSceneCfg):
    object = BEAKER_500_CFG.replace(spawn=BEAKER_500_CFG.spawn.replace(func=spawn_hidden_cylinder))
    glass = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Object/glass", spawn=sim_utils.UsdFileCfg(usd_path=GLASS_USD))

    def __post_init__(self):
        super().__post_init__()
        shorten_barrier(self)
