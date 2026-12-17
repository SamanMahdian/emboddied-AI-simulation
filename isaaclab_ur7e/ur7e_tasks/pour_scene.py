"""Scene for pouring: one beaker filled with small beads, one empty beaker, both 500 ml.

Beads instead of a liquid, because thousands of liquid simulations would be too much for my GPU. 25 beads of 22 mm
need about as much room in the beaker as 250 ml (139 ml of beads and the gaps between them), so one bead
stands for 10 ml.
"""
import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg, RigidObjectCollectionCfg
from isaaclab.sim import schemas
from isaaclab.sim.utils import bind_physics_material, bind_visual_material, clone, create_prim, get_current_stage
from isaaclab.utils import configclass

from .cart_scene import BEAKER_500_CFG, BEAKER_500_HEIGHT, GLASS_USD, CartCameraSceneCfg, CartSceneCfg, hide_collision_shapes

BEADS, BEAD_RADIUS, BEAD_MASS = 25, 0.011, 0.010  # 250 g in total
WALLS, WALL, FLOOR_THICKNESS = 16, 0.004, 0.005


@clone
def spawn_hollow_beaker(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Beaker that can be filled: a ring of flat boxes and a floor, together one rigid body."""
    create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    geo = prim_path + "/geometry"
    create_prim(geo, "Xform")
    cfg.physics_material.func(geo + "/material", cfg.physics_material)
    cfg.visual_material.func(geo + "/look", cfg.visual_material)
    r = cfg.radius - WALL / 2
    width = 2 * cfg.radius * math.tan(math.pi / WALLS)
    parts = [(geo + "/floor", "Cylinder", (0.0, 0.0, -cfg.height / 2 + FLOOR_THICKNESS / 2), None, None,
              {"radius": cfg.radius - 0.001, "height": FLOOR_THICKNESS})]
    for i in range(WALLS):
        a = 2 * math.pi * i / WALLS
        parts.append((f"{geo}/wall_{i}", "Cube", (r * math.cos(a), r * math.sin(a), 0.0),
                      (math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)), (WALL, width, cfg.height), {"size": 1.0}))
    for path, kind, pos, rot, scale, attributes in parts:
        create_prim(path, kind, translation=pos, orientation=rot, scale=scale, attributes=attributes)
        schemas.define_collision_properties(path, cfg.collision_props)
        bind_physics_material(path, geo + "/material")
        bind_visual_material(path, geo + "/look")
    schemas.define_mass_properties(prim_path, cfg.mass_props)
    schemas.define_rigid_body_properties(prim_path, cfg.rigid_props)
    return get_current_stage().GetPrimAtPath(prim_path)


def spawn_hidden_hollow_beaker(prim_path, cfg, *args, **kwargs):
    return hide_collision_shapes(spawn_hollow_beaker(prim_path, cfg, *args, **kwargs))


def hollow_beaker(name, pos, visible=True):
    spawn = BEAKER_500_CFG.spawn.copy()
    spawn.func = spawn_hollow_beaker if visible else spawn_hidden_hollow_beaker  # hidden: the glass model is shown instead
    spawn.collision_props = sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0)
    spawn.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.8, 0.9), opacity=0.35)
    return RigidObjectCfg(prim_path="{ENV_REGEX_NS}/" + name, init_state=RigidObjectCfg.InitialStateCfg(pos=pos), spawn=spawn)


def bead_positions():
    """Start positions in the beaker frame: layers of one bead in the middle and six around it."""
    out = []
    for i in range(BEADS):
        layer, k = divmod(i, 7)
        a = math.radians(60 * k + 30 * (layer % 2))
        r = 0.0 if k == 0 else 0.0245
        z = -BEAKER_500_HEIGHT / 2 + FLOOR_THICKNESS + BEAD_RADIUS + 0.0005 + layer * (2 * BEAD_RADIUS + 0.0005)
        out.append((r * math.cos(a), r * math.sin(a), z))
    return out


def bead(i):
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Bead_" + str(i),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.3, 0.5, 0.05 + 0.03 * i)),
        spawn=sim_utils.SphereCfg(
            radius=BEAD_RADIUS,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                solver_position_iteration_count=8, max_depenetration_velocity=1.0, linear_damping=0.1, angular_damping=0.5
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=BEAD_MASS),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
            # with 0.05 they all shot out at once and flew over the other beaker
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.3, dynamic_friction=0.3, friction_combine_mode="min"
            ),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.35, 0.85), roughness=0.15),
        ),
    )


@configclass
class PourSceneCfg(CartSceneCfg):
    object = hollow_beaker("Object", (0.575, 0.24, BEAKER_500_HEIGHT / 2 + 0.001))
    receiver = hollow_beaker("Receiver", (0.575, -0.265, BEAKER_500_HEIGHT / 2 + 0.001))
    beads = RigidObjectCollectionCfg(rigid_objects={f"bead_{i}": bead(i) for i in range(BEADS)})
    barrier = None
    barrier_contact = None


@configclass
class PourDrySceneCfg(PourSceneCfg):
    """Without beads, faster. Their weight is added to the beaker.

    The empty beaker can't be touched here. The policy from the side grasp puts its beaker down at the end, and
    hitting the other one ended every episode before it could learn to stay up.
    """

    beads = None

    def __post_init__(self):
        super().__post_init__()
        self.object.spawn.mass_props.mass += BEADS * BEAD_MASS
        self.receiver.spawn.rigid_props.kinematic_enabled = True
        self.receiver.spawn.collision_props.collision_enabled = False


@configclass
class PourCameraSceneCfg(CartCameraSceneCfg):
    """With the cameras and two glass beakers."""

    object = hollow_beaker("Object", (0.575, 0.24, BEAKER_500_HEIGHT / 2 + 0.001), visible=False)
    receiver = hollow_beaker("Receiver", (0.575, -0.265, BEAKER_500_HEIGHT / 2 + 0.001), visible=False)
    glass = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Object/glass", spawn=sim_utils.UsdFileCfg(usd_path=GLASS_USD))
    receiver_glass = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Receiver/glass", spawn=sim_utils.UsdFileCfg(usd_path=GLASS_USD))
    beads = RigidObjectCollectionCfg(rigid_objects={f"bead_{i}": bead(i) for i in range(BEADS)})
    barrier = None
    barrier_contact = None
