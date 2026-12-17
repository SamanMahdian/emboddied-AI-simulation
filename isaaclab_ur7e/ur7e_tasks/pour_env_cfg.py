"""Pouring: grasp the half full beaker from the side, carry it to the empty one, pour 100 ml, turn it upright again."""
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg

from . import mdp, pour_mdp
from .actions import SpeedLimitedJointPositionActionCfg
from .lift_env_cfg import ARM, ActionsCfg, ObservationsCfg, UR7eBeakerLiftEnvCfg
from .pour_scene import PourCameraSceneCfg, PourDrySceneCfg, PourSceneCfg
from .robot import ARM_JOINTS
from .side_grasp_env_cfg import GRASP_HEIGHT, START_POSE

CARRY = {"carry_height": 0.14}  # low, the lip is about 4 cm above the other beaker while pouring


@configclass
class PourActionsCfg(ActionsCfg):
    arm_action = SpeedLimitedJointPositionActionCfg(
        asset_name="robot", joint_names=ARM_JOINTS, use_default_offset=True,
        scale={"shoulder_.*": 0.5, "elbow_joint": 0.5, "wrist_[12]_joint": 0.5, "wrist_3_joint": 1.0},  # wrist_3 pours
        pour_speed=0.025, up_axis=(0.0, -1.0, 0.0),
    )


@configclass
class PourObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        target = None
        beaker_axis = ObsTerm(func=pour_mdp.axis_w)
        receiver_pos = ObsTerm(func=pour_mdp.receiver_pos)
        lip = ObsTerm(func=pour_mdp.lip_to_receiver)
        fill = ObsTerm(func=pour_mdp.fill_levels)
        missing = ObsTerm(func=pour_mdp.missing)

    policy: PolicyCfg = PolicyCfg()


@configclass
class PourRewardsCfg:
    # every stage pays more than staying in the one before
    reaching = RewTerm(func=mdp.side_reaching, weight=1.0, params={"std": 0.2, "height": GRASP_HEIGHT})
    reaching_fine = RewTerm(func=mdp.side_reaching, weight=2.0, params={"std": 0.05, "height": GRASP_HEIGHT})
    holding = RewTerm(func=pour_mdp.holding, weight=2.0, params={"height": GRASP_HEIGHT})
    lifted = RewTerm(func=pour_mdp.lifted, weight=15.0, params=CARRY)
    to_receiver = RewTerm(func=pour_mdp.to_receiver, weight=40.0, params=CARRY)
    # without this one it stopped 20 cm away, at_receiver only starts to pay at about 10 cm
    near_receiver = RewTerm(func=pour_mdp.at_receiver, weight=20.0, params={"std": 0.15, **CARRY})
    at_receiver = RewTerm(func=pour_mdp.at_receiver, weight=10.0, params=CARRY)
    tilting = RewTerm(func=pour_mdp.tilting, weight=60.0, params=CARRY)
    amount = RewTerm(func=pour_mdp.amount, weight=60.0)
    back_upright = RewTerm(func=pour_mdp.back_upright, weight=80.0, params=CARRY)
    spilled = RewTerm(func=pour_mdp.beads_spilled, weight=-200.0)  # -8 for one bead
    gripper_closed_action = RewTerm(func=mdp.gripper_action_excess, weight=-0.2, params={"sign": -1.0})
    gripper_open_action = RewTerm(func=mdp.gripper_action_excess, weight=-0.2, params={"sign": 1.0})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=mdp.joint_vel_l2_capped, weight=-1e-4, params={"asset_cfg": ARM})


@configclass
class PourTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    beaker_fell = DoneTerm(func=pour_mdp.source_fell)
    receiver_moved = DoneTerm(func=pour_mdp.receiver_moved)


@configclass
class PourEventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_beakers = EventTerm(
        func=pour_mdp.reset_beakers, mode="reset",
        params={"source": ((0.50, 0.62), (0.20, 0.28)), "receiver": ((0.50, 0.62), (-0.29, -0.24))},
    )


@configclass
class PourCurriculumCfg:
    action_rate = CurrTerm(func=mdp.modify_reward_weight, params={"term_name": "action_rate", "weight": -1e-2, "num_steps": 1000 * 24})


@configclass
class UR7eBeakerPourEnvCfg(UR7eBeakerLiftEnvCfg):
    scene: PourSceneCfg = PourSceneCfg(num_envs=1024, env_spacing=3.0, replicate_physics=True)
    observations: PourObservationsCfg = PourObservationsCfg()
    actions: PourActionsCfg = PourActionsCfg()
    commands = None
    rewards: PourRewardsCfg = PourRewardsCfg()
    terminations: PourTerminationsCfg = PourTerminationsCfg()
    events: PourEventCfg = PourEventCfg()
    curriculum: PourCurriculumCfg = PourCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.decimation = 4
        self.sim.render_interval = self.decimation
        self.episode_length_s = 20.0
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 128 * 1024
        self.sim.physx.gpu_max_rigid_contact_count = 2**22
        self.sim.physx.gpu_max_rigid_patch_count = 2**19
        self.observations.policy.joint_vel.clip = (-6.0, 6.0)
        self.scene.robot.init_state.joint_pos.update(START_POSE)


@configclass
class UR7eBeakerPourDryEnvCfg(UR7eBeakerPourEnvCfg):
    """First stage: grasp, carry and tilt without beads. Then continue with UR7e-Beaker-Pour-v0."""

    scene: PourDrySceneCfg = PourDrySceneCfg(num_envs=4096, env_spacing=3.0)

    def __post_init__(self):
        super().__post_init__()
        # random fill levels, so the policy doesn't rely on the constant value and isn't surprised by the beads later
        self.observations.policy.fill.noise = UniformNoiseCfg(n_min=-0.5, n_max=0.5)
        self.curriculum.action_rate = None


@configclass
class UR7eBeakerPourDryEnvCfg_PLAY(UR7eBeakerPourDryEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16


@configclass
class UR7eBeakerPourEnvCfg_PLAY(UR7eBeakerPourEnvCfg):
    """With the cameras and the glass beakers, for record_views.py."""

    scene: PourCameraSceneCfg = PourCameraSceneCfg(num_envs=1, env_spacing=5.0)

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.enable_corruption = False
        self.sim.render.enable_translucency = True
        self.sim.render.enable_reflections = True
