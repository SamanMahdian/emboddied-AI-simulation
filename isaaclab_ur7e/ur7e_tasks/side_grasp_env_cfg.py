"""Grasp a 500 ml beaker from the side, carry it over the barrier and put it down. Slow and smooth."""
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import mdp
from .actions import SpeedLimitedJointPositionActionCfg
from .cart_scene import BARRIER_SIZE, BEAKER_500_HEIGHT, SideGraspCameraSceneCfg, SideGraspSceneCfg
from .lift_env_cfg import ActionsCfg, TerminationsCfg
from .pick_place_env_cfg import SPOT, PickPlaceRewardsCfg, UR7eBeakerPickPlaceEnvCfg
from .robot import ARM_JOINTS

GRASP_HEIGHT = 0.07  # m above the beaker bottom. Lower and the wrist gets close to the table
CARRY_HEIGHT = BARRIER_SIZE[2] + 0.04

# gripper horizontal, pointing away from the robot, wrist camera on top, TCP at (0.50, 0.0, 0.28)
START_POSE = dict(zip(ARM_JOINTS, (-0.483, -1.968, 2.430, -0.462, 1.202, 3.142)))


@configclass
class SideActionsCfg(ActionsCfg):
    arm_action = SpeedLimitedJointPositionActionCfg(
        asset_name="robot", joint_names=ARM_JOINTS, scale=0.5, use_default_offset=True
    )


@configclass
class SideRewardsCfg(PickPlaceRewardsCfg):
    # same stages as pick and place, but everything up to the carrying needs a level gripper
    reaching = RewTerm(func=mdp.side_reaching, weight=1.0, params={"std": 0.2, "height": GRASP_HEIGHT})
    reaching_fine = RewTerm(func=mdp.side_reaching, weight=2.0, params={"std": 0.05, "height": GRASP_HEIGHT})
    pointing_down = None
    closing = RewTerm(func=mdp.side_closing, weight=2.0, params={"height": GRASP_HEIGHT})
    lifted = RewTerm(func=mdp.side_lifted, weight=15.0, params={"minimal_height": CARRY_HEIGHT, **SPOT})
    transport = RewTerm(func=mdp.side_transport_linear, weight=25.0, params={"minimal_height": CARRY_HEIGHT, **SPOT})
    transport_fine = RewTerm(func=mdp.side_transport, weight=10.0, params={"std": 0.1, "minimal_height": CARRY_HEIGHT, **SPOT})


@configclass
class SideTerminationsCfg(TerminationsCfg):
    barrier_hit = DoneTerm(func=mdp.barrier_hit)


@configclass
class SideCurriculumCfg:
    # 24 steps = 1 iteration. First grasp and place, then the barrier rises
    gripper_closed_action = CurrTerm(
        func=mdp.modify_reward_weight, params={"term_name": "gripper_closed_action", "weight": -10.0, "num_steps": 500 * 24}
    )
    action_rate = CurrTerm(func=mdp.modify_reward_weight, params={"term_name": "action_rate", "weight": -1e-2, "num_steps": 700 * 24})
    barrier_height = CurrTerm(func=mdp.raise_barrier, params={"height": BARRIER_SIZE[2], "start": 1200 * 24, "end": 1900 * 24})


@configclass
class UR7eBeakerSideEnvCfg(UR7eBeakerPickPlaceEnvCfg):
    scene: SideGraspSceneCfg = SideGraspSceneCfg(num_envs=1024, env_spacing=3.0)
    actions: SideActionsCfg = SideActionsCfg()
    rewards: SideRewardsCfg = SideRewardsCfg()
    terminations: SideTerminationsCfg = SideTerminationsCfg()
    curriculum: SideCurriculumCfg = SideCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.decimation = 4  # 25 actions per second
        self.sim.render_interval = self.decimation
        self.episode_length_s = 16.0
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 64 * 1024
        self.scene.robot.init_state.joint_pos.update(START_POSE)
        # beaker x 0.50 to 0.65, y 0.20 to 0.28, spot on the other side of the barrier
        self.events.reset_beaker.params["pose_range"] = {"x": (-0.075, 0.075), "y": (-0.04, 0.04), "z": (0.0, 0.0)}
        self.commands.object_pose.resampling_time_range = (17.0, 17.0)
        r = self.commands.object_pose.ranges
        r.pos_x, r.pos_y = (0.50, 0.65), (-0.28, -0.20)
        r.pos_z = (BEAKER_500_HEIGHT / 2, BEAKER_500_HEIGHT / 2)


@configclass
class UR7eBeakerSideEnvCfg_PLAY(UR7eBeakerSideEnvCfg):
    """With the cameras and the glass beaker, for record_views.py."""

    scene: SideGraspCameraSceneCfg = SideGraspCameraSceneCfg(num_envs=1, env_spacing=5.0)

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.enable_corruption = False
        self.commands.object_pose.debug_vis = False
        self.sim.render.enable_translucency = True
        self.sim.render.enable_reflections = True
