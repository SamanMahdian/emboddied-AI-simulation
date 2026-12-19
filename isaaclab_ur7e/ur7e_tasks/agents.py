"""rsl_rl PPO settings. Based on Isaac Lab's reach (UR10) and lift (Franka) configs."""
from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class ReachPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1000
    save_interval = 50
    experiment_name = "ur7e_reach"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[64, 64],
        critic_hidden_dims=[64, 64],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=8,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class LiftPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "ur7e_beaker_lift"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.5,
        # the goal and beaker positions only vary by a few cm, without normalization the policy ignores the goal
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 128, 64],
        critic_hidden_dims=[256, 128, 64],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.004,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.98,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class PickPlacePPORunnerCfg(LiftPPORunnerCfg):
    max_iterations = 2500
    experiment_name = "ur7e_beaker_pick_place"

    def __post_init__(self):
        self.algorithm.entropy_coef = 0.004


@configclass
class ObstaclePPORunnerCfg(PickPlacePPORunnerCfg):
    max_iterations = 2000  # on top of a finished pick and place policy (train.py --init_from)
    experiment_name = "ur7e_beaker_obstacle"

    def __post_init__(self):
        # lower than for pick and place, so the finished policy doesn't lose its precision again
        self.algorithm.entropy_coef = 0.001


@configclass
class SidePPORunnerCfg(PickPlacePPORunnerCfg):
    max_iterations = 3000
    experiment_name = "ur7e_beaker_side"

    def __post_init__(self):
        # the arm is 4 times slower here, so the policy has to look further ahead
        self.algorithm.gamma = 0.99


@configclass
class PourPPORunnerCfg(SidePPORunnerCfg):
    max_iterations = 3000
    experiment_name = "ur7e_beaker_pour"


@configclass
class LiftDRPPORunnerCfg(LiftPPORunnerCfg):
    max_iterations = 1000  # on top of a finished lift policy (train.py --init_from)
    experiment_name = "ur7e_beaker_lift_dr"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}

    def __post_init__(self):
        # with 0.004 the exploration noise kept growing and the finished policy got worse again
        self.algorithm.entropy_coef = 0.0005


@configclass
class WeighPlacePPORunnerCfg(SidePPORunnerCfg):
    max_iterations = 800  # on top of the side grasp policy (transfer_to_weighing.py)
    experiment_name = "ur7e_weigh_place"

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.entropy_coef = 0.001


@configclass
class WeighLookPPORunnerCfg(SidePPORunnerCfg):
    max_iterations = 800
    experiment_name = "ur7e_weigh_look"


@configclass
class WeighPourPPORunnerCfg(WeighPlacePPORunnerCfg):
    experiment_name = "ur7e_weigh_pour"


@configclass
class WeighReturnPPORunnerCfg(WeighPlacePPORunnerCfg):
    experiment_name = "ur7e_weigh_return"


@configclass
class WeighReadyPPORunnerCfg(SidePPORunnerCfg):
    max_iterations = 300
    experiment_name = "ur7e_weigh_ready"
