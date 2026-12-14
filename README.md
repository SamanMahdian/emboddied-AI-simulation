# Embodied AI simulation

Robot learning projects with a UR7e and a Robotiq 2F-140 gripper, in MuJoCo
and Isaac Lab. They are based on the kind of work I did during my robotics
internship (RL for reaching, lifting a beaker, pick and place), rebuilt from
scratch with public robot models only.

![pick and place](ur7e-mujoco-scene/media/pick_place.gif)

| project | sim | what it shows |
|---|---|---|
| [UR7e + 2F-140 scene](ur7e-mujoco-scene) | MuJoCo | robot model checked against UR's DH table, IK, scripted pick and place |
| [Reach with PPO (GPU)](ur7e-reach-isaaclab) | Isaac Lab | GPU-parallel RL with rsl_rl |
| [Beaker lift with RL](ur7e-beaker-lift-isaaclab) | Isaac Lab | reward design for grasping and lifting |
| [Pick and place](ur7e-pick-place-isaaclab) | Isaac Lab | placing upright and releasing |
| [Reach with PPO (CPU)](ur7e-reach-mujoco-ppo) | MuJoCo | same reach task on CPU with Stable-Baselines3 |
| [Robustness study](beaker-lift-robustness) | Isaac Lab | domain randomization vs. heavier, slippery beakers and noisy positions |
| [Scripted baseline](ur7e-scripted-pick-baseline) | MuJoCo | IK pick and place, how much position error it can take |
| [Demo recording](mujoco-demo-recording) | MuJoCo | keyboard teleop and scripted demos |
| [Imitation learning](beaker-lift-imitation) | MuJoCo | behavior cloning vs. action chunking, success vs. number of demos |
| [Policy on URSim](ur-policy-to-ursim) | URSim | running a trained policy through ur_rtde |
| [Learned policy vs. detector + IK](lab-pipelines-comparison) | MuJoCo | two pick-and-place pipelines tested on distractors, new color, new beaker size |

[isaaclab_ur7e](isaaclab_ur7e) has the Isaac Lab task code shared by the four Isaac Lab projects.

## Setup

MuJoCo projects (any PC, no GPU needed):

```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r ur7e-mujoco-scene/requirements.txt
```

then each folder's own `requirements.txt`. Isaac Lab projects: see
[isaaclab_ur7e](isaaclab_ur7e/README.md).
