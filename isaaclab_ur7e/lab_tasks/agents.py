"""rsl_rl PPO settings, same as for my UR7e tasks."""
from isaaclab.utils import configclass

from ur7e_tasks.agents import LiftPPORunnerCfg


@configclass
class TubePPORunnerCfg(LiftPPORunnerCfg):
    max_iterations = 1500
    experiment_name = "panda_tube_rack"

    def __post_init__(self):
        self.algorithm.gamma = 0.99  # slow motion, so it has to look further ahead
        # with 0.5 and 0.004 the policy stopped trying new things before it had found the hole
        self.policy.init_noise_std = 0.8
        self.algorithm.entropy_coef = 0.008
