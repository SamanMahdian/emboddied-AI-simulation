"""Beaker lift: grasp the beaker and lift it to a goal point in the air, keep it upright.

Reward structure follows Isaac Lab's Franka cube lift (reach -> lifted ->
goal tracking), plus a tilt penalty because a real beaker would spill.
"""
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import mdp
from .robot import ARM_JOINTS, FLANGE_BODY, GRIPPER_CLOSED, GRIPPER_JOINT, GRIPPER_OPEN
from .scene import UR7eBeakerSceneCfg

ARM = SceneEntityCfg("robot", joint_names=ARM_JOINTS)


@configclass
class CommandsCfg:
    object_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=FLANGE_BODY,
        resampling_time_range=(7.0, 7.0),  # longer than the episode: one goal per episode
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.40, 0.60), pos_y=(-0.20, 0.20), pos_z=(0.20, 0.35), roll=(0.0, 0.0), pitch=(0.0, 0.0), yaw=(0.0, 0.0)
        ),
    )


@configclass
class ActionsCfg:
    arm_action = mdp.JointPositionActionCfg(asset_name="robot", joint_names=ARM_JOINTS, scale=0.5, use_default_offset=True)
    gripper_action = mdp.BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=[GRIPPER_JOINT],
        open_command_expr={GRIPPER_JOINT: GRIPPER_OPEN},
        close_command_expr={GRIPPER_JOINT: GRIPPER_CLOSED},
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": ARM})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": ARM})
        gripper = ObsTerm(func=mdp.gripper_pos)
        tcp_pos = ObsTerm(func=mdp.tcp_pos_b)
        beaker_pos = ObsTerm(func=mdp.object_pos_b)
        target = ObsTerm(func=mdp.generated_commands, params={"command_name": "object_pose"})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")
    reset_beaker = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.10, 0.10), "y": (-0.15, 0.15), "z": (0.0, 0.0)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )


@configclass
class RewardsCfg:
    reaching = RewTerm(func=mdp.tcp_beaker_distance_tanh, weight=1.0, params={"std": 0.1})
    reaching_fine = RewTerm(func=mdp.tcp_beaker_distance_tanh, weight=2.0, params={"std": 0.05})
    pointing_down = RewTerm(func=mdp.tool_pointing_down, weight=0.1)
    closing = RewTerm(func=mdp.closing_on_beaker, weight=2.0)
    lifted = RewTerm(func=mdp.beaker_lifted, weight=15.0, params={"minimal_height": 0.04})
    goal_tracking = RewTerm(
        func=mdp.beaker_goal_distance_tanh, weight=16.0,
        params={"std": 0.3, "minimal_height": 0.04, "command_name": "object_pose"},
    )
    goal_tracking_fine = RewTerm(
        func=mdp.beaker_goal_distance_tanh, weight=10.0,
        params={"std": 0.1, "minimal_height": 0.04, "command_name": "object_pose"},
    )
    tilt = RewTerm(func=mdp.beaker_tilt_penalty, weight=-2.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4, params={"asset_cfg": ARM})


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    beaker_dropped = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("object")})
    beaker_fell = DoneTerm(func=mdp.beaker_fell)


@configclass
class CurriculumCfg:
    action_rate = CurrTerm(func=mdp.modify_reward_weight, params={"term_name": "action_rate", "weight": -1e-2, "num_steps": 15000})
    joint_vel = CurrTerm(func=mdp.modify_reward_weight, params={"term_name": "joint_vel", "weight": -1e-2, "num_steps": 15000})


@configclass
class UR7eBeakerLiftEnvCfg(ManagerBasedRLEnvCfg):
    scene: UR7eBeakerSceneCfg = UR7eBeakerSceneCfg(num_envs=1024, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 2
        self.episode_length_s = 6.0
        self.sim.dt = 0.01
        self.sim.render_interval = self.decimation
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 16 * 1024
        self.sim.physx.friction_correlation_distance = 0.00625
        self.viewer.eye = (1.8, 1.4, 1.0)
        self.viewer.lookat = (0.4, 0.0, 0.2)
        self.viewer.origin_type = "env"


@configclass
class UR7eBeakerLiftEnvCfg_PLAY(UR7eBeakerLiftEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
