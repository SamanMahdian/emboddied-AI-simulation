"""OpenArm with two arms, the tube and the two racks of the Panda task.

The wrists of the OpenArm only turn 45 deg each way, so straight down the arms hardly reach the table. The left gripper takes the
cap steeply from above (75 deg down, turned 35 deg inwards), the right one takes the tube body flatter (30 deg down, 20 deg
inwards). With these directions, and the left fingers opening only to 18 mm, the two hands keep 8 mm from each other at the handover and the right hand stays 9 mm above
the rack. I found them with scripts/handover_geometry.py: the room between the hands from the meshes, the reach by solving the
inverse kinematics from 32 random arm poses per point. Collisions between the two arms are off in the simulation, so this
room is the only thing that keeps the hands apart.
"""
from isaaclab.utils import configclass
from isaaclab_assets.robots.openarm import OPENARM_BI_HIGH_PD_CFG

from .tube_scene import SEAT, TubeSceneCfg, rack, video_camera

TABLE = 0.20  # table top above the robot base
TOOL = 0.093  # point between the fingertips in front of the hand
START = {"left": (0.32, 0.22, 0.25), "right": (0.30, -0.22, 0.25)}  # tools in the start pose, table top = 0
ORIENTATION = {"left": (0.0392, 0.9456, -0.2981, 0.1245), "right": (-0.0868, 0.8529, 0.1504, 0.4924)}  # wxyz
WORKSPACE = {"left": ((0.20, -0.05, 0.095), (0.45, 0.32, 0.34)), "right": ((0.20, -0.30, 0.070), (0.45, 0.08, 0.34))}

_right = (-0.44, 0.67, 0.25, 1.96, 0.71, 0.29, -0.55)
_left = (-0.97, -1.07, 1.06, 1.62, -1.30, -0.14, 1.30)
OPENARM = OPENARM_BI_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
OPENARM.init_state.pos = (0.0, 0.0, -TABLE)
OPENARM.init_state.joint_pos = {
    **{f"openarm_right_joint{i + 1}": v for i, v in enumerate(_right)},
    **{f"openarm_left_joint{i + 1}": v for i, v in enumerate(_left)},
    "openarm_left_finger_joint.*": 0.018,
    "openarm_right_finger_joint.*": 0.044,
}
OPENARM.spawn.articulation_props.enabled_self_collisions = False
OPENARM.actuators["openarm_gripper"].effort_limit_sim = 15.0


@configclass
class HandoverSceneCfg(TubeSceneCfg):
    robot = OPENARM
    start_rack = rack("StartRack", (0.33, 0.23, 0.0), (0.85, 0.85, 0.87))
    goal_rack = rack("GoalRack", (0.32, -0.22, 0.0), (0.85, 0.35, 0.03))

    def __post_init__(self):
        self.object = self.object.copy()
        self.object.init_state.pos = (0.33, 0.23, SEAT + 0.001)
        self.table = self.table.copy()
        self.table.init_state.pos = (0.47, 0.0, -0.025)  # in front of the robot column
        self.table.spawn.size = (0.70, 1.0, 0.05)


@configclass
class HandoverCameraSceneCfg(HandoverSceneCfg):
    """With two cameras, for videos."""

    view_far = video_camera("ViewFar", (1.55, 0.75, 0.75), (0.10, 0.0, 0.18), 45)
    view_near = video_camera("ViewNear", (0.95, -0.30, 0.35), (0.30, 0.0, 0.14), 45)
