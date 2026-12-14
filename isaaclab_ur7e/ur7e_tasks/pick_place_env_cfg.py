"""Pick and place: pick the beaker up and put it down on a target spot, upright, and let go."""
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import mdp
from .lift_env_cfg import ARM, UR7eBeakerLiftEnvCfg
from .scene import BEAKER_HEIGHT


@configclass
class PickPlaceRewardsCfg:
    reaching = RewTerm(func=mdp.tcp_beaker_distance_tanh, weight=1.0, params={"std": 0.1})
    lifted = RewTerm(func=mdp.beaker_lifted, weight=5.0, params={"minimal_height": 0.03})
    # carried towards the spot (only counts while lifted)
    transport = RewTerm(
        func=mdp.beaker_goal_distance_tanh, weight=10.0,
        params={"std": 0.3, "minimal_height": 0.03, "command_name": "object_pose"},
    )
    xy_fine = RewTerm(func=mdp.beaker_xy_goal_distance_tanh, weight=5.0, params={"command_name": "object_pose", "std": 0.05})
    placed = RewTerm(func=mdp.beaker_placed, weight=30.0, params={"command_name": "object_pose"})
    tilt = RewTerm(func=mdp.beaker_tilt_penalty, weight=-2.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4, params={"asset_cfg": ARM})


@configclass
class PickPlaceTerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    success = DoneTerm(func=mdp.beaker_placed_done, params={"command_name": "object_pose"})
    beaker_dropped = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": -0.05, "asset_cfg": SceneEntityCfg("object")})
    beaker_fell = DoneTerm(func=mdp.beaker_fell)


@configclass
class UR7eBeakerPickPlaceEnvCfg(UR7eBeakerLiftEnvCfg):
    rewards: PickPlaceRewardsCfg = PickPlaceRewardsCfg()
    terminations: PickPlaceTerminationsCfg = PickPlaceTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 10.0
        # beaker starts on the left half, the spot is on the right half of the table
        self.events.reset_beaker.params["pose_range"] = {"x": (-0.10, 0.10), "y": (-0.05, 0.10), "z": (0.0, 0.0)}
        self.commands.object_pose.resampling_time_range = (10.0, 10.0)
        r = self.commands.object_pose.ranges
        r.pos_x, r.pos_y = (0.40, 0.60), (-0.30, -0.10)
        r.pos_z = (BEAKER_HEIGHT / 2, BEAKER_HEIGHT / 2)  # on the table


@configclass
class UR7eBeakerPickPlaceEnvCfg_PLAY(UR7eBeakerPickPlaceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
