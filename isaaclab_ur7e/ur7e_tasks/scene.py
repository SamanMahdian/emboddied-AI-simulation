"""Table, beaker and robot, shared by all UR7e tasks.

World frame = robot base. The table top is at z = 0, like in my MuJoCo scene.
"""
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from .robot import UR7E_2F140_CFG

BEAKER_RADIUS = 0.035   # 250 ml beaker, ~70 mm diameter
BEAKER_HEIGHT = 0.095
BEAKER_MASS = 0.1       # kg
BEAKER_START = (0.5, 0.1, BEAKER_HEIGHT / 2 + 0.001)

BEAKER_CFG = RigidObjectCfg(
    prim_path="{ENV_REGEX_NS}/Object",
    init_state=RigidObjectCfg.InitialStateCfg(pos=BEAKER_START, rot=(1.0, 0.0, 0.0, 0.0)),
    spawn=sim_utils.CylinderCfg(
        radius=BEAKER_RADIUS,
        height=BEAKER_HEIGHT,
        axis="Z",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            solver_position_iteration_count=16,
            solver_velocity_iteration_count=1,
            max_depenetration_velocity=5.0,
            disable_gravity=False,
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=BEAKER_MASS),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.8, dynamic_friction=0.8),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.75, 0.88, 0.95), opacity=0.5, roughness=0.1),
    ),
)


@configclass
class UR7eSceneCfg(InteractiveSceneCfg):
    robot = UR7E_2F140_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # 1.2 x 0.8 m lab bench, top at z = 0, robot mounted near the back edge
    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.4, 0.0, -0.025)),
        spawn=sim_utils.CuboidCfg(
            size=(1.2, 0.8, 0.05),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.78, 0.8, 0.82)),
        ),
    )

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.75)),
        spawn=sim_utils.GroundPlaneCfg(),
    )

    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )


@configclass
class UR7eBeakerSceneCfg(UR7eSceneCfg):
    object = BEAKER_CFG
