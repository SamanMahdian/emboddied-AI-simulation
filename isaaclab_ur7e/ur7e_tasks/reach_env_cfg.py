"""Reach: move the TCP to random points above the table, gripper pointing down."""
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from . import mdp
from .robot import ARM_JOINTS, FLANGE_BODY
from .scene import UR7eSceneCfg

ARM = SceneEntityCfg("robot", joint_names=ARM_JOINTS)


@configclass
class CommandsCfg:
    # only the position is used, the orientation reward is "point down"
    ee_pose = mdp.UniformPoseCommandCfg(
        asset_name="robot",
        body_name=FLANGE_BODY,
        resampling_time_range=(4.0, 4.0),
        debug_vis=True,
        ranges=mdp.UniformPoseCommandCfg.Ranges(
            pos_x=(0.30, 0.65), pos_y=(-0.30, 0.30), pos_z=(0.10, 0.40), roll=(0.0, 0.0), pitch=(0.0, 0.0), yaw=(0.0, 0.0)
        ),
    )


@configclass
class ActionsCfg:
    arm_action = mdp.JointPositionActionCfg(asset_name="robot", joint_names=ARM_JOINTS, scale=0.5, use_default_offset=True)


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": ARM}, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": ARM}, noise=Unoise(n_min=-0.01, n_max=0.01),
                            clip=(-6.0, 6.0))  # see mdp.joint_vel_l2_capped
        tcp_pos = ObsTerm(func=mdp.tcp_pos_b)
        target = ObsTerm(func=mdp.generated_commands, params={"command_name": "ee_pose"})
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    reset_all = EventTerm(func=mdp.reset_scene_to_default, mode="reset")  # also the gripper joints
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={"asset_cfg": ARM, "position_range": (-0.2, 0.2), "velocity_range": (0.0, 0.0)},
    )


@configclass
class RewardsCfg:
    position_error = RewTerm(func=mdp.tcp_goal_distance, weight=-0.2, params={"command_name": "ee_pose"})
    position_fine = RewTerm(func=mdp.tcp_goal_distance_tanh, weight=0.1, params={"command_name": "ee_pose", "std": 0.1})
    pointing_down = RewTerm(func=mdp.tool_pointing_down, weight=0.05)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=mdp.joint_vel_l2_capped, weight=-1e-4, params={"asset_cfg": ARM})


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CurriculumCfg:
    # smoother motions once it knows where to go
    action_rate = CurrTerm(func=mdp.modify_reward_weight, params={"term_name": "action_rate", "weight": -0.005, "num_steps": 4500})
    joint_vel = CurrTerm(func=mdp.modify_reward_weight, params={"term_name": "joint_vel", "weight": -0.001, "num_steps": 4500})


@configclass
class UR7eReachEnvCfg(ManagerBasedRLEnvCfg):
    scene: UR7eSceneCfg = UR7eSceneCfg(num_envs=1024, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        self.decimation = 2
        self.episode_length_s = 12.0
        self.sim.dt = 0.01  # 100 Hz physics, 50 Hz policy
        self.sim.render_interval = self.decimation
        self.viewer.eye = (1.8, 1.4, 1.0)
        self.viewer.lookat = (0.4, 0.0, 0.2)
        self.viewer.origin_type = "env"


@configclass
class UR7eReachEnvCfg_PLAY(UR7eReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
