# ur7e_tasks: UR7e + Robotiq 2F-140 tasks for Isaac Lab

Shared code for the Isaac Lab projects in this repo:

| task id | project |
|---|---|
| `UR7e-Reach-v0` | [ur7e-reach-isaaclab](../ur7e-reach-isaaclab) |
| `UR7e-Beaker-Lift-v0` | [ur7e-beaker-lift-isaaclab](../ur7e-beaker-lift-isaaclab) |
| `UR7e-Beaker-PickPlace-v0` | [ur7e-pick-place-isaaclab](../ur7e-pick-place-isaaclab) |
| `UR7e-Beaker-Lift-DR-v0` | [beaker-lift-robustness](../beaker-lift-robustness) |

Each one also has a `-Play-v0` version with 16 envs and no observation noise.

## Install (Windows 11, Isaac Lab 2.3.2 / Isaac Sim 5.1)

Isaac Lab goes next to this repo, not inside it:

```
cd $HOME
py -3.11 -m venv env_isaaclab
env_isaaclab\Scripts\activate
pip install -U torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com
git clone --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
isaaclab.bat --install
cd $HOME\emboddied-AI-simulation
pip install -e isaaclab_ur7e
```

All commands below run from the repo root with `env_isaaclab` active.
Training logs go to `logs/` (not in git).

The first start of Isaac Sim takes several minutes (shader cache), that's normal.

## First check

```
python isaaclab_ur7e/scripts/check_asset.py --headless
```

It prints the joint and body names, checks the names in
`ur7e_tasks/robot.py`, and closes the gripper once. Fix the names in
`robot.py` if anything is reported missing.

## Files

| file | |
|---|---|
| `ur7e_tasks/robot.py` | UR7e + 2F-140 articulation (UR5e USD, same kinematics as the UR7e) |
| `ur7e_tasks/scene.py` | table and 250 ml beaker |
| `ur7e_tasks/mdp.py` | TCP, beaker observations, rewards and terminations |
| `ur7e_tasks/*_env_cfg.py` | one config per task |
| `ur7e_tasks/agents.py` | rsl_rl PPO settings |
| `scripts/train.py`, `play.py`, `cli_args.py` | Isaac Lab's rsl_rl scripts (v2.3.2, BSD-3) with one extra import line |
| `scripts/evaluate.py` | success rate over N episodes, plus fixed test conditions for the robustness study |
| `scripts/plot_tb.py` | plots from the tensorboard logs |

## Notes for an 8 GB GPU
- always train with `--headless`
- start with `--num_envs 512` and go up while it fits (`nvidia-smi` shows memory)
- record videos only with `play.py --video`, not during training
