"""UR7e + Robotiq 2F-140 tasks for Isaac Lab. Importing this registers them."""
import gymnasium as gym

TASKS = {
    "UR7e-Reach-v0": ("reach_env_cfg:UR7eReachEnvCfg", "agents:ReachPPORunnerCfg"),
    "UR7e-Beaker-Lift-v0": ("lift_env_cfg:UR7eBeakerLiftEnvCfg", "agents:LiftPPORunnerCfg"),
    "UR7e-Beaker-PickPlace-v0": ("pick_place_env_cfg:UR7eBeakerPickPlaceEnvCfg", "agents:PickPlacePPORunnerCfg"),
    "UR7e-Beaker-Obstacle-v0": ("obstacle_env_cfg:UR7eBeakerObstacleEnvCfg", "agents:ObstaclePPORunnerCfg"),
    "UR7e-Beaker-Obstacle-Strict-v0": ("obstacle_env_cfg:UR7eBeakerObstacleStrictEnvCfg", "agents:ObstaclePPORunnerCfg"),
    "UR7e-Beaker-Side-v0": ("side_grasp_env_cfg:UR7eBeakerSideEnvCfg", "agents:SidePPORunnerCfg"),
    "UR7e-Beaker-Pour-Dry-v0": ("pour_env_cfg:UR7eBeakerPourDryEnvCfg", "agents:PourPPORunnerCfg"),
    "UR7e-Beaker-Pour-v0": ("pour_env_cfg:UR7eBeakerPourEnvCfg", "agents:PourPPORunnerCfg"),
    "UR7e-Beaker-Lift-DR-v0": ("lift_dr_env_cfg:UR7eBeakerLiftDREnvCfg", "agents:LiftDRPPORunnerCfg"),
}

for task_id, (env_cfg, agent_cfg) in TASKS.items():
    for suffix, cfg in [("", env_cfg), ("-Play", env_cfg + "_PLAY")]:
        gym.register(
            id=task_id.replace("-v0", f"{suffix}-v0"),
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": f"{__name__}.{cfg}",
                "rsl_rl_cfg_entry_point": f"{__name__}.{agent_cfg}",
            },
        )
