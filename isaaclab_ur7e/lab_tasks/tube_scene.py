"""Franka Panda, a 15 ml centrifuge tube and two racks.

All parts are simple shapes. The tube has the size of a usual 15 ml tube (17 mm body, 22 mm cap, 120 mm long), filled
with about 10 ml. The holes are 20 mm wide, so there are 1.7 mm of room on each side.
"""
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import schemas
from isaaclab.sim.spawners.spawner_cfg import RigidObjectSpawnerCfg
from isaaclab.sim.utils import bind_physics_material, bind_visual_material, clone, create_prim, get_current_stage
from isaaclab.utils import configclass
from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

from ur7e_tasks.cart_scene import camera, look_at

TUBE_RADIUS, CAP_RADIUS, TUBE_LENGTH, CAP_LENGTH, TUBE_MASS = 0.0083, 0.011, 0.118, 0.020, 0.020
GRASP_HEIGHT = TUBE_LENGTH - CAP_LENGTH / 2  # middle of the cap
HOLE, PITCH, ROWS, COLUMNS = 0.020, 0.032, 2, 3  # rows along x, columns along y
RACK_HEIGHT, RACK_FLOOR = 0.060, 0.005
SEAT = RACK_FLOOR  # tube bottom above the table when it stands in a rack


def _parts(prim_path, cfg, parts, translation, orientation):
    """One rigid body from simple shapes. parts: name, kind, position, scale, attributes, material, collision."""
    create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    geo = prim_path + "/geometry"
    create_prim(geo, "Xform")
    cfg.physics_material.func(geo + "/material", cfg.physics_material)
    for name, color in cfg.colors.items():
        look = sim_utils.PreviewSurfaceCfg(diffuse_color=color[:3], opacity=color[3], roughness=0.35)
        look.func(f"{geo}/look_{name}", look)
    for name, kind, pos, scale, attributes, color, collision in parts:
        path = f"{geo}/{name}"
        create_prim(path, kind, translation=pos, scale=scale, attributes=attributes)
        if collision:
            schemas.define_collision_properties(path, cfg.collision_props)
            bind_physics_material(path, geo + "/material")
        bind_visual_material(path, f"{geo}/look_{color}")
    schemas.define_mass_properties(prim_path, cfg.mass_props)
    schemas.define_rigid_body_properties(prim_path, cfg.rigid_props)
    return get_current_stage().GetPrimAtPath(prim_path)


@clone
def spawn_tube(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """The origin is at the lower end. The round end helps to find the hole."""
    body = TUBE_LENGTH - CAP_LENGTH + 0.005
    return _parts(prim_path, cfg, [
        ("body", "Capsule", (0.0, 0.0, body / 2), None, {"radius": TUBE_RADIUS, "height": body - 2 * TUBE_RADIUS, "axis": "Z"}, "body", True),
        # not transparent: the renderer then also showed the tube through the rack
        ("liquid", "Capsule", (0.0, 0.0, 0.0315), None, {"radius": TUBE_RADIUS + 0.0001, "height": 0.046, "axis": "Z"}, "liquid", False),
        ("cap", "Cylinder", (0.0, 0.0, GRASP_HEIGHT), None, {"radius": CAP_RADIUS, "height": CAP_LENGTH, "axis": "Z"}, "cap", True),
    ], translation, orientation)


@clone
def spawn_rack(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Block with ROWS x COLUMNS square holes, the origin is in the middle of the bottom."""
    wall = PITCH - HOLE
    lx, ly = ROWS * PITCH + wall, COLUMNS * PITCH + wall
    z, h = RACK_FLOOR + (RACK_HEIGHT - RACK_FLOOR) / 2, RACK_HEIGHT - RACK_FLOOR
    cube = {"size": 1.0}
    parts = [("floor", "Cube", (0.0, 0.0, RACK_FLOOR / 2), (lx, ly, RACK_FLOOR), cube, "rack", True)]
    for i in range(ROWS + 1):
        parts.append((f"x_{i}", "Cube", ((i - ROWS / 2) * PITCH, 0.0, z), (wall, ly, h), cube, "rack", True))
    for j in range(COLUMNS + 1):
        parts.append((f"y_{j}", "Cube", (0.0, (j - COLUMNS / 2) * PITCH, z), (lx - 0.0002, wall, h - 0.0002), cube, "rack", True))
    return _parts(prim_path, cfg, parts, translation, orientation)


def hole_position(index):
    """Middle of hole number index in the rack frame."""
    i, j = divmod(index, COLUMNS)
    return ((i - (ROWS - 1) / 2) * PITCH, (j - (COLUMNS - 1) / 2) * PITCH, SEAT)


def video_camera(name, eye, target, hfov, width=1280, height=960):
    return camera(name, eye, look_at(eye, target), hfov, width, height)


@configclass
class PartsCfg(RigidObjectSpawnerCfg):
    func = None
    colors: dict = {}
    physics_material: sim_utils.RigidBodyMaterialCfg = sim_utils.RigidBodyMaterialCfg(static_friction=0.6, dynamic_friction=0.5)


CONTACT = sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0)

TUBE_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Object",
    init_state=RigidObjectCfg.InitialStateCfg(pos=(0.48, 0.18, SEAT + 0.001)),
    spawn=PartsCfg(
        func=spawn_tube,
        colors={"body": (0.80, 0.84, 0.86, 1.0), "liquid": (0.70, 0.10, 0.05, 1.0), "cap": (0.05, 0.2, 0.65, 1.0)},
        mass_props=sim_utils.MassPropertiesCfg(mass=TUBE_MASS),
        collision_props=CONTACT,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            solver_position_iteration_count=16, solver_velocity_iteration_count=1, max_depenetration_velocity=1.0
        ),
    ),
)


def rack(name, pos, color):
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos),
        spawn=PartsCfg(
            func=spawn_rack, colors={"rack": (*color, 1.0)}, mass_props=sim_utils.MassPropertiesCfg(mass=0.3), collision_props=CONTACT,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),  # stands firmly on the table
        ),
    )


PANDA = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
# tool at (0.45, 0.0, 0.32), pointing straight down
PANDA.init_state.joint_pos = {
    "panda_joint1": 0.0, "panda_joint2": -0.3, "panda_joint3": 0.0, "panda_joint4": -2.4,
    "panda_joint5": 0.0, "panda_joint6": 2.1, "panda_joint7": 0.785, "panda_finger_joint.*": 0.04,
}
# 15 N is enough for a tube, the default of 200 N is far more than the real hand has
PANDA.actuators["panda_hand"].effort_limit_sim = 15.0


@configclass
class TubeSceneCfg(InteractiveSceneCfg):
    robot = PANDA
    object = TUBE_CFG
    start_rack = rack("StartRack", (0.48, 0.18, 0.0), (0.85, 0.85, 0.87))
    goal_rack = rack("GoalRack", (0.48, -0.18, 0.0), (0.85, 0.35, 0.03))
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.35, 0.0, -0.025)),
        spawn=sim_utils.CuboidCfg(
            size=(1.1, 1.0, 0.05),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.22, 0.27), roughness=0.6),
        ),
    )
    ground = AssetBaseCfg(
        prim_path="/World/ground", init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.75)), spawn=sim_utils.GroundPlaneCfg()
    )
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=1300.0))


@configclass
class TubeCameraSceneCfg(TubeSceneCfg):
    """With two cameras, for videos."""

    view_far = video_camera("ViewFar", (1.45, 0.75, 0.80), (0.33, 0.0, 0.27), 45)
    view_near = video_camera("ViewNear", (0.95, -0.55, 0.40), (0.47, -0.02, 0.09), 45)
