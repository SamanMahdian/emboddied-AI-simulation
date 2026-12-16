"""Beaker lift with domain randomization.

Same task as the plain beaker lift. On every reset the beaker mass, friction and start position
change, the arm gains change a bit, and the beaker position the policy sees
gets noise (like a camera estimate would have).
"""
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from . import mdp
from .lift_env_cfg import ARM, ObservationsCfg, UR7eBeakerLiftEnvCfg

# one place for all ranges, so evaluate.py can use the same numbers
DR = {
    "beaker_mass": (0.05, 0.30),        # kg (empty to half full)
    "beaker_friction": (0.4, 1.0),
    "arm_gain_scale": (0.8, 1.2),
    "beaker_pos_noise": 0.01,           # m, uniform +-
    "beaker_xy_range": 0.15,            # m, start position +- (plain lift uses x 0.10 / y 0.15)
}


@configclass
class DRObservationsCfg(ObservationsCfg):
    # the critic is only used in training, so it may see the real beaker position without noise
    critic: ObservationsCfg.PolicyCfg = ObservationsCfg.PolicyCfg()


@configclass
class UR7eBeakerLiftDREnvCfg(UR7eBeakerLiftEnvCfg):
    observations: DRObservationsCfg = DRObservationsCfg()

    def __post_init__(self):
        super().__post_init__()
        # see mdp.joint_vel_l2_capped
        self.rewards.joint_vel.func = mdp.joint_vel_l2_capped
        self.observations.policy.joint_vel.clip = (-6.0, 6.0)
        self.observations.critic.joint_vel.clip = (-6.0, 6.0)

        n = DR["beaker_pos_noise"]
        self.observations.policy.beaker_pos.noise = Unoise(n_min=-n, n_max=n)

        xy = DR["beaker_xy_range"]
        self.events.reset_beaker.params["pose_range"] = {"x": (-xy, xy), "y": (-xy, xy), "z": (0.0, 0.0)}

        self.events.beaker_mass = EventTerm(
            func=mdp.randomize_rigid_body_mass,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("object"),
                "mass_distribution_params": DR["beaker_mass"],
                "operation": "abs",
            },
        )
        self.events.beaker_friction = EventTerm(
            func=mdp.randomize_rigid_body_material,
            mode="startup",  # PhysX materials can only be set at startup
            params={
                "asset_cfg": SceneEntityCfg("object"),
                "static_friction_range": DR["beaker_friction"],
                "dynamic_friction_range": DR["beaker_friction"],
                "restitution_range": (0.0, 0.0),
                "num_buckets": 64,
            },
        )
        self.events.arm_gains = EventTerm(
            func=mdp.randomize_actuator_gains,
            mode="reset",
            params={
                "asset_cfg": ARM,
                "stiffness_distribution_params": DR["arm_gain_scale"],
                "damping_distribution_params": DR["arm_gain_scale"],
                "operation": "scale",
                "distribution": "uniform",
            },
        )


@configclass
class UR7eBeakerLiftDREnvCfg_PLAY(UR7eBeakerLiftDREnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
