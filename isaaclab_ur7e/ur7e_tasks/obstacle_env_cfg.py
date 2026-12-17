"""Pick and place over a barrier, with a speed limit. Robot on the cart, see cart_scene.py."""
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import mdp
from .cart_scene import BARRIER_SIZE, CartCameraSceneCfg, CartSceneCfg
from .lift_env_cfg import ARM, TerminationsCfg
from .pick_place_env_cfg import SPOT, PickPlaceCurriculumCfg, PickPlaceRewardsCfg, UR7eBeakerPickPlaceEnvCfg

JOINT_SPEED_LIMIT = 1.0  # rad/s, hard limit in the simulated joints (the real arm could do about 3)
TCP_SPEED_LIMIT = 0.5    # m/s, above this it costs reward
CARRY_HEIGHT = BARRIER_SIZE[2] + 0.04


@configclass
class ObstacleRewardsCfg(PickPlaceRewardsCfg):
    # lifting pays up to 4 cm above the barrier, everything after that is like pick and place
    lifted = RewTerm(func=mdp.beaker_lifted_or_on_spot, weight=15.0, params={"minimal_height": CARRY_HEIGHT, **SPOT})
    transport = RewTerm(func=mdp.beaker_transport, weight=10.0, params={"std": 0.3, "minimal_height": CARRY_HEIGHT, **SPOT})
    transport_fine = RewTerm(func=mdp.beaker_transport, weight=10.0, params={"std": 0.1, "minimal_height": CARRY_HEIGHT, **SPOT})
    # both small at first, otherwise it forgets how to grasp before it learns to go over (see the curriculum)
    barrier_contact = RewTerm(func=mdp.barrier_contact, weight=-1.0)
    tcp_speed = RewTerm(func=mdp.tcp_speed_excess, weight=-1.0, params={"limit": TCP_SPEED_LIMIT})


@configclass
class ObstacleCurriculumCfg(PickPlaceCurriculumCfg):
    # The pick and place policy fails if the barrier (0 %) or the speed limit (10 %) comes all at once.
    # 24 steps = 1 iteration: from 300 to 900 the barrier rises out of the table and the arm gets slower.
    barrier_height = CurrTerm(
        func=mdp.raise_barrier, params={"height": BARRIER_SIZE[2], "start": 300 * 24, "end": 900 * 24}
    )
    joint_speed = CurrTerm(
        func=mdp.lower_joint_speed_limit,
        params={"fast": 3.14, "slow": JOINT_SPEED_LIMIT, "start": 300 * 24, "end": 900 * 24, "asset_cfg": ARM},
    )
    # full penalties after that
    barrier_contact = CurrTerm(
        func=mdp.modify_reward_weight, params={"term_name": "barrier_contact", "weight": -10.0, "num_steps": 1000 * 24}
    )
    tcp_speed = CurrTerm(func=mdp.modify_reward_weight, params={"term_name": "tcp_speed", "weight": -20.0, "num_steps": 1000 * 24})


@configclass
class UR7eBeakerObstacleEnvCfg(UR7eBeakerPickPlaceEnvCfg):
    scene: CartSceneCfg = CartSceneCfg(num_envs=1024, env_spacing=3.0)
    rewards: ObstacleRewardsCfg = ObstacleRewardsCfg()
    curriculum: ObstacleCurriculumCfg = ObstacleCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 12.0
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 64 * 1024  # the barrier and cart need more than the lift
        for group in ("shoulder", "elbow", "wrist"):
            self.scene.robot.actuators[group].velocity_limit_sim = JOINT_SPEED_LIMIT
        # beaker on the left of the barrier (y = 0.17 to 0.28), spot on the right
        self.events.reset_beaker.params["pose_range"] = {"x": (-0.10, 0.10), "y": (0.07, 0.18), "z": (0.0, 0.0)}
        self.commands.object_pose.resampling_time_range = (13.0, 13.0)
        self.commands.object_pose.ranges.pos_y = (-0.28, -0.17)


@configclass
class UR7eBeakerObstacleEnvCfg_PLAY(UR7eBeakerObstacleEnvCfg):
    """With the cameras, needs --enable_cameras."""

    scene: CartCameraSceneCfg = CartCameraSceneCfg(num_envs=1, env_spacing=5.0)

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.enable_corruption = False
        self.commands.object_pose.debug_vis = False
        # needed to see glass, both are off by default
        self.sim.render.enable_translucency = True
        self.sim.render.enable_reflections = True


# ---------- second training stage ----------
# After the first stage the beaker arrives in 97 % of the episodes, but the robot touches the
# barrier in 11.6 % of them and moves at 1.3 m/s. Being early on the spot pays more than the
# penalties cost. So now a contact ends the episode and speeding gets really expensive.

@configclass
class StrictTerminationsCfg(TerminationsCfg):
    barrier_hit = DoneTerm(func=mdp.barrier_hit)


@configclass
class StrictCurriculumCfg:
    tcp_speed = CurrTerm(
        func=mdp.ramp_reward_weight,
        params={"term_name": "tcp_speed", "first": -20.0, "last": -300.0, "start": 100 * 24, "end": 600 * 24},
    )


@configclass
class UR7eBeakerObstacleStrictEnvCfg(UR7eBeakerObstacleEnvCfg):
    terminations: StrictTerminationsCfg = StrictTerminationsCfg()
    curriculum: StrictCurriculumCfg = StrictCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        # the weights that the first stage ends with
        self.rewards.gripper_closed_action.weight = -10.0
        self.rewards.action_rate.weight = -1e-2
        self.rewards.joint_vel.weight = -1e-2
        self.rewards.barrier_contact.weight = -10.0
        self.rewards.tcp_speed.weight = -20.0


@configclass
class UR7eBeakerObstacleStrictEnvCfg_PLAY(UR7eBeakerObstacleEnvCfg_PLAY):
    pass
