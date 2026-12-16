"""Pick and place: pick the beaker up and put it down on a target spot, upright, and let go."""
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from . import mdp
from .lift_env_cfg import ARM, CurriculumCfg, UR7eBeakerLiftEnvCfg
from .scene import BEAKER_HEIGHT

SPOT = {"command_name": "object_pose"}


@configclass
class PickPlaceRewardsCfg:
    # Every stage has to pay more than staying in the one before: holding the beaker over
    # the spot (5 cm up) gives about 60 per step, standing on the spot about 85, released about 135.
    reaching = RewTerm(func=mdp.tcp_beaker_distance_tanh, weight=1.0, params={"std": 0.1})
    reaching_fine = RewTerm(func=mdp.tcp_beaker_distance_tanh, weight=2.0, params={"std": 0.05})
    pointing_down = RewTerm(func=mdp.pointing_down_at_beaker, weight=0.5)
    closing = RewTerm(func=mdp.closing_on_beaker, weight=2.0)
    lifted = RewTerm(func=mdp.beaker_lifted_or_on_spot, weight=15.0, params={"minimal_height": 0.05, **SPOT})
    transport = RewTerm(func=mdp.beaker_transport, weight=10.0, params={"std": 0.3, "minimal_height": 0.05, **SPOT})
    transport_fine = RewTerm(func=mdp.beaker_transport, weight=10.0, params={"std": 0.1, "minimal_height": 0.05, **SPOT})
    lowered = RewTerm(func=mdp.beaker_lowered, weight=45.0, params=SPOT)
    released = RewTerm(func=mdp.beaker_released, weight=20.0, params=SPOT)
    placed = RewTerm(func=mdp.beaker_placed, weight=30.0, params=SPOT)
    gripper_closed_action = RewTerm(func=mdp.gripper_action_excess, weight=-0.2, params={"sign": -1.0})
    gripper_open_action = RewTerm(func=mdp.gripper_action_excess, weight=-0.2, params={"sign": 1.0})
    tilt = RewTerm(func=mdp.beaker_tilt_penalty, weight=-2.0)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1e-4)
    joint_vel = RewTerm(func=mdp.joint_vel_l2_capped, weight=-1e-4, params={"asset_cfg": ARM})


@configclass
class PickPlaceCurriculumCfg(CurriculumCfg):
    # first learn to grasp, then (after 500 iterations) make it try out letting go
    gripper_closed_action = CurrTerm(
        func=mdp.modify_reward_weight, params={"term_name": "gripper_closed_action", "weight": -10.0, "num_steps": 12000}
    )


@configclass
class UR7eBeakerPickPlaceEnvCfg(UR7eBeakerLiftEnvCfg):
    rewards: PickPlaceRewardsCfg = PickPlaceRewardsCfg()
    curriculum: PickPlaceCurriculumCfg = PickPlaceCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 10.0
        self.observations.policy.joint_vel.clip = (-6.0, 6.0)  # see mdp.joint_vel_l2_capped
        # beaker starts on the left half, the spot is on the right half of the table
        self.events.reset_beaker.params["pose_range"] = {"x": (-0.10, 0.10), "y": (-0.05, 0.10), "z": (0.0, 0.0)}
        self.commands.object_pose.resampling_time_range = (11.0, 11.0)  # longer than the episode: one spot per episode
        r = self.commands.object_pose.ranges
        r.pos_x, r.pos_y = (0.40, 0.60), (-0.30, -0.10)
        r.pos_z = (BEAKER_HEIGHT / 2, BEAKER_HEIGHT / 2)  # on the table


@configclass
class UR7eBeakerPickPlaceEnvCfg_PLAY(UR7eBeakerPickPlaceEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
