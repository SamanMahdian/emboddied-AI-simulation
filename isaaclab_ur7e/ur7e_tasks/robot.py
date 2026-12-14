"""UR7e + Robotiq 2F-140 for Isaac Lab.

Isaac Sim has no UR7e asset. The UR7e has the same kinematics as the UR5e
(same DH table on universal-robots.com), so I use the UR5e USD from the Isaac
Sim asset library with the 2F-140 gripper variant. Gains and gripper actuators
are taken from Isaac Lab's UR10e + 2F-140 config (UR10e_ROBOTIQ_GRIPPER_CFG),
which uses the same gripper.

Run scripts/check_asset.py once after installing to make sure the USD and the
names below are right on your Isaac Sim version.
"""
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

ARM_USD = f"{ISAAC_NUCLEUS_DIR}/Robots/UniversalRobots/ur5e/ur5e.usd"
GRIPPER_VARIANT = {"Gripper": "Robotiq_2f_140"}

ARM_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
FLANGE_BODY = "wrist_3_link"
# the TCP is the middle point between these two bodies (the finger pads)
FINGER_PAD_BODIES = ["left_inner_finger_pad", "right_inner_finger_pad"]
GRIPPER_JOINT = "finger_joint"
GRIPPER_OPEN = 0.0
GRIPPER_CLOSED = 0.7  # rad, 2F-140 finger_joint upper limit

UR7E_2F140_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=ARM_USD,
        variants=GRIPPER_VARIANT,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            # the real UR controller compensates gravity, so no gravity on the arm links
            disable_gravity=True,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False, solver_position_iteration_count=16, solver_velocity_iteration_count=1
        ),
        activate_contact_sensors=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # tool pointing down above the table (same home pose as my MuJoCo scene)
        joint_pos={
            "shoulder_pan_joint": 3.1416,
            "shoulder_lift_joint": -1.5708,
            "elbow_joint": 1.5708,
            "wrist_1_joint": -1.5708,
            "wrist_2_joint": -1.5708,
            "wrist_3_joint": 0.0,
            "finger_joint": 0.0,
            ".*_inner_finger_joint": 0.0,
            ".*_inner_finger_pad_joint": 0.0,
            ".*_outer_.*_joint": 0.0,
        },
        pos=(0.0, 0.0, 0.0),
        rot=(1.0, 0.0, 0.0, 0.0),
    ),
    actuators={
        "shoulder": ImplicitActuatorCfg(joint_names_expr=["shoulder_.*"], stiffness=1320.0, damping=72.66),
        "elbow": ImplicitActuatorCfg(joint_names_expr=["elbow_joint"], stiffness=600.0, damping=34.64),
        "wrist": ImplicitActuatorCfg(joint_names_expr=["wrist_.*"], stiffness=216.0, damping=29.39),
        # 2F-140: one driven joint, the rest of the linkage follows
        "gripper_drive": ImplicitActuatorCfg(
            joint_names_expr=["finger_joint"], effort_limit_sim=10.0, velocity_limit_sim=1.0, stiffness=11.25, damping=0.1
        ),
        "gripper_finger": ImplicitActuatorCfg(
            joint_names_expr=[".*_inner_finger_joint"], effort_limit_sim=1.0, velocity_limit_sim=1.0, stiffness=0.2, damping=0.001
        ),
        "gripper_passive": ImplicitActuatorCfg(
            joint_names_expr=[".*_inner_finger_pad_joint", ".*_outer_finger_joint", "right_outer_knuckle_joint"],
            effort_limit_sim=1.0, velocity_limit_sim=1.0, stiffness=0.0, damping=0.0,
        ),
    },
)
