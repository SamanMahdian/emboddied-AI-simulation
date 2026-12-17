# ur7e_tasks: UR7e + Robotiq 2F-140 tasks for Isaac Lab

Shared code for the Isaac Lab projects in this repo:

| task id | project |
|---|---|
| `UR7e-Reach-v0` | [ur7e-reach-isaaclab](../ur7e-reach-isaaclab) |
| `UR7e-Beaker-Lift-v0` | [ur7e-beaker-lift-isaaclab](../ur7e-beaker-lift-isaaclab) |
| `UR7e-Beaker-PickPlace-v0` | [ur7e-pick-place-isaaclab](../ur7e-pick-place-isaaclab) |
| `UR7e-Beaker-Obstacle-v0`, `UR7e-Beaker-Obstacle-Strict-v0` | [ur7e-obstacle-pick-place-isaaclab](../ur7e-obstacle-pick-place-isaaclab) |
| `UR7e-Beaker-Side-v0` | [ur7e-side-grasp-isaaclab](../ur7e-side-grasp-isaaclab) |
| `UR7e-Beaker-Pour-Dry-v0`, `UR7e-Beaker-Pour-v0` | [ur7e-pouring-isaaclab](../ur7e-pouring-isaaclab) |
| `UR7e-Beaker-Lift-DR-v0` | [beaker-lift-robustness](../beaker-lift-robustness) |

Each one also has a `-Play-v0` version with 16 envs and no observation noise (obstacle, side grasp and pouring:
1 env and all cameras, for `record_views.py`).

What failed during training and how I fixed it, with videos: [TRAINING_NOTES.md](TRAINING_NOTES.md)

## Install (Windows 11, Isaac Lab 2.3.2 / Isaac Sim 5.0)

This is the setup I trained with: the standalone Isaac Sim 5.0 unzipped to
`C:\isaac-sim`, and Isaac Lab next to this repo in its own Python environment,
so Isaac Sim itself stays unchanged. In a cmd window:

```
cd %USERPROFILE%
git clone --branch v2.3.2 https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
C:\isaac-sim\kit\python\python.exe -m venv env_isaaclab
(echo C:\isaac-sim\site& echo C:\isaac-sim\exts\omni.isaac.ml_archive\pip_prebundle)> env_isaaclab\Lib\site-packages\isaacsim_paths.pth
env_isaaclab\Scripts\activate
python -m pip install setuptools==78.1.1 wheel
pip install --no-build-isolation flatdict==4.0.1
pip install -e source\isaaclab -e source\isaaclab_assets -e source\isaaclab_tasks -e source\isaaclab_rl[rsl-rl] matplotlib
pip uninstall -y torch torchvision
pip install tensordict==0.9.1
cd ..\emboddied-AI-simulation
pip install --no-deps --no-build-isolation -e isaaclab_ur7e
```

pip pulls in a CPU-only torch, so it is removed again. The GPU version
(2.7.0+cu128) comes with Isaac Sim. tensordict 0.9.1 is a version that works with it.

Then, once per cmd window and from the repo root:

```
isaaclab_ur7e\isaac_env.bat
```

All commands in the project READMEs assume this. Training logs go to `logs/`
(not in git). The first start of Isaac Sim takes a few minutes.

### Newer NVIDIA drivers

Isaac Sim 5.0 crashes at startup with my driver (616.64) when it uses Vulkan. The same
crash is reported for [Isaac Sim 5.1](https://github.com/isaac-sim/IsaacSim/issues/912).
Starting it with DirectX 12 works:

```
--kit_args=--/app/vulkan=false
```

Add this to every command if Isaac Sim crashes in `rtx.scenedb`. I used it for all runs here.

## First check

```
python isaaclab_ur7e/scripts/build_robot_usd.py --headless
python isaaclab_ur7e/scripts/check_asset.py --headless
```

The first one builds the robot (needed once). NVIDIA's UR5e file only has the
2F-85 gripper, the 2F-140 only comes with their UR10e, so the script puts the
UR10e's 2F-140 on the UR5e. It also replaces the closed finger linkage with
mimic joints: with the original one the linkage came apart during training and
the fingers went into the beaker.

The second one prints the joint and body names, checks the names in
`ur7e_tasks/robot.py`, and closes the gripper once.

## Files

| file | |
|---|---|
| `isaac_env.bat` | sets the Isaac Sim paths and activates the environment |
| `ur7e_tasks/robot.py` | UR7e + 2F-140 articulation (UR5e arm, same kinematics as the UR7e) |
| `ur7e_tasks/scene.py` | table and 250 ml beaker |
| `ur7e_tasks/cart_scene.py` | mobile cart, barrier, wrist camera and ZED 2i |
| `ur7e_tasks/actions.py` | joint action with a speed and acceleration limit, and slow tilting for pouring |
| `ur7e_tasks/pour_scene.py`, `pour_mdp.py` | two hollow beakers with beads, and the terms for pouring |
| `ur7e_tasks/mdp.py` | TCP, beaker observations, rewards and terminations |
| `ur7e_tasks/*_env_cfg.py` | one config per task |
| `ur7e_tasks/agents.py` | rsl_rl PPO settings |
| `scripts/train.py`, `play.py`, `cli_args.py` | Isaac Lab's rsl_rl scripts (v2.3.2, BSD-3), they also import `ur7e_tasks` and exit directly at the end. I added `--init_from` to `train.py`, to start from a finished policy |
| `scripts/build_robot_usd.py`, `check_asset.py` | build and check the robot, see above |
| `scripts/evaluate.py` | success rate over N episodes, plus fixed test conditions for the robustness study |
| `scripts/record_views.py` | videos from all cameras of the cart scene |
| `scripts/build_beaker_usd.py` | builds the 500 ml glass beaker for the videos |
| `scripts/transfer_to_pouring.py` | start policy for pouring from a side grasp policy |
| `scripts/teach_turn_back.py` | teaches the pouring policy when to turn the beaker back, from a simple rule |
| `scripts/export_policy.py` | small policy file for publishing and an ONNX version, see [policies](../policies) |
| `scripts/set_noise.py` | changes the exploration noise of one action in a checkpoint |
| `scripts/plot_tb.py` | plots from the tensorboard logs |

## Notes for an 8 GB GPU
- always train with `--headless`
- `--num_envs 4096` needs about 3.8 GB for all tasks here, about 75,000 to 85,000 steps per second on my RTX 4060 Ti
- record videos only with `play.py --video`, not during training
