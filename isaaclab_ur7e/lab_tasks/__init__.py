"""Lab tasks with other robots than the UR7e. Importing this registers them."""
import gymnasium as gym

TASKS = {
    "Panda-Tube-Rack-v0": ("tube_env_cfg:PandaTubeEnvCfg", "agents:TubePPORunnerCfg"),
    "OpenArm-Handover-v0": ("handover_env_cfg:OpenArmHandoverEnvCfg", "agents:HandoverPPORunnerCfg"),
    "Ridgeback-Tube-Transport-v0": ("mobile_env_cfg:MobileTubeEnvCfg", "agents:MobilePPORunnerCfg"),
    "OpenArm-Handover-Train-v0": ("handover_env_cfg:OpenArmHandoverTrainEnvCfg", "agents:HandoverPPORunnerCfg"),
}

for task_id, (env_cfg, agent_cfg) in TASKS.items():
    for suffix, cfg in [("", env_cfg), ("-Play", env_cfg + "_PLAY")]:
        gym.register(
            id=task_id.replace("-v0", f"{suffix}-v0"),
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": f"{__name__}.{cfg}", "rsl_rl_cfg_entry_point": f"{__name__}.{agent_cfg}"},
        )
