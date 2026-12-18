"""Clearpath Ridgeback with a Franka Panda drives a test tube from one lab bench to another, 1.8 m apart.

The robot model (Isaac Lab asset) moves its base with three joints: forward, sideways and turning. There are no simulated
wheels, the base glides like an ideal holonomic base. The turning joint stays at 0 in this task.

Env frame: bench tops at z = 0, floor at z = -0.75. Tube and racks are the ones of the Panda task.
"""
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.ridgeback_franka import RIDGEBACK_FRANKA_PANDA_CFG
from pxr import Sdf, UsdPhysics

from .tube_scene import SEAT, TubeSceneCfg, rack, video_camera

BENCH = 0.75  # bench height
STATIONS = {"start": -0.9, "goal": 0.9}  # y of the two benches
RACK_X = 0.75  # rack middle in front of the robot, base at x = 0


def spawn_pinned(prim_path, cfg, *args, **kwargs):
    """The model has no fixed root link: its root floats and only rests on the floor. This pins it, so the base moves
    only through its joints."""
    prim = sim_utils.spawn_from_usd(prim_path, cfg, *args, **kwargs)
    for path in sim_utils.find_matching_prim_paths(prim_path):
        joint = UsdPhysics.FixedJoint.Define(prim.GetStage(), path + "/world/pin_to_floor")
        joint.CreateBody1Rel().SetTargets([Sdf.Path(path + "/world")])
    return prim


ROBOT = RIDGEBACK_FRANKA_PANDA_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
ROBOT.spawn = ROBOT.spawn.replace(
    func=spawn_pinned,
    # like the Panda of the other task (FRANKA_PANDA_HIGH_PD_CFG): no gravity on the robot, so the arm doesn't sag
    rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
)
ROBOT.init_state.pos = (0.0, 0.0, -BENCH)
# tool 0.62 m in front of the base middle, 0.25 m above the bench, pointing down
ROBOT.init_state.joint_pos = {
    "dummy_base_.*": 0.0,
    "panda_joint1": -0.01, "panda_joint2": -0.41, "panda_joint3": 0.0, "panda_joint4": -1.41,
    "panda_joint5": 0.0, "panda_joint6": 1.01, "panda_joint7": 0.78, "panda_finger_joint.*": 0.04,
}
# arm and hand gains of the Panda task (FRANKA_PANDA_HIGH_PD_CFG). With the gains of this model (800/40 and a 1e5 hand) the
# tube often slipped out of the fingers.
for part in ["panda_shoulder", "panda_forearm"]:
    ROBOT.actuators[part].stiffness, ROBOT.actuators[part].damping = 400.0, 80.0
ROBOT.actuators["panda_hand"].stiffness, ROBOT.actuators["panda_hand"].damping = 2e3, 1e2
ROBOT.actuators["panda_hand"].effort_limit_sim = 15.0  # like in the Panda task


def bench(name, y):
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.85, y, -BENCH / 2)),
        spawn=sim_utils.CuboidCfg(
            size=(0.6, 1.0, BENCH),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.18, 0.22, 0.27), roughness=0.6),
        ),
    )


@configclass
class MobileSceneCfg(TubeSceneCfg):
    robot = ROBOT
    start_rack = rack("StartRack", (RACK_X, STATIONS["start"], 0.0), (0.85, 0.85, 0.87))
    goal_rack = rack("GoalRack", (RACK_X, STATIONS["goal"], 0.0), (0.85, 0.35, 0.03))
    table = None
    start_bench = bench("StartBench", STATIONS["start"])
    goal_bench = bench("GoalBench", STATIONS["goal"])

    def __post_init__(self):
        self.object = self.object.copy()
        self.object.init_state.pos = (RACK_X, STATIONS["start"], SEAT + 0.001)


@configclass
class MobileCameraSceneCfg(MobileSceneCfg):
    """With two cameras, for videos."""

    view_far = video_camera("ViewFar", (-1.5, -2.5, 1.4), (0.5, 0.0, -0.25), 48)
    view_near = video_camera("ViewNear", (-0.35, 0.0, 2.1), (0.62, 0.0, -0.1), 80)
