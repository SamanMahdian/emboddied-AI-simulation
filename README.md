# Embodied AI simulation: robot manipulation with UR7e and Franka Panda

Robot learning and manipulation projects in **MuJoCo** and **NVIDIA Isaac Lab**,
built around two arms: a **Universal Robots UR7e** with a **Robotiq 2F-140**
gripper and a **Franka Emika Panda**. The projects cover the full path of a
manipulation skill, from the robot model and scripted baselines, through
reinforcement learning and imitation learning, to robustness tests and
running a policy through the real robot interface (URSim / ur_rtde).

They are based on the kind of work I did during my robotics internship and
master thesis (RL for reaching, beaker lifting and pick and place on a UR7e,
imitation learning, comparing manipulation pipelines). Everything here is
rebuilt from scratch with public robot models only.

<p>
<img src="mujoco-task-suite/media/tasks_ur7e.gif" width="45%">
<img src="mujoco-task-suite/media/tasks_panda.gif" width="45%">
</p>

## Projects

### Foundations: robot models and scenes

| project | sim | what it shows | key result |
|---|---|---|---|
| [UR7e + 2F-140 scene](ur7e-mujoco-scene) | MuJoCo | arm + gripper merged from two sources, checked against UR's DH table, IK, scripted pick and place | FK error 0.000 mm vs. DH over 1000 poses |
| [Franka Panda scene](franka-mujoco-scene) | MuJoCo | second robot in the same layout, 7-joint IK with null-space posture control | IK median error 0.04 mm over 500 targets |
| [isaaclab_ur7e](isaaclab_ur7e) | Isaac Lab | shared Isaac Lab task package (robot config, scenes, MDP terms, all tasks) | - |

### Scripted manipulation and evaluation

| project | sim | what it shows | key result |
|---|---|---|---|
| [Task suite: UR7e vs. Panda](mujoco-task-suite) | MuJoCo | 5 tasks (lift, push, stack, drawer, bin), same code on both robots, perception error sweep | 5,000 episodes; grasping tolerant to 20 mm error, stacking breaks above 5 mm |
| [Scripted pick baseline](ur7e-scripted-pick-baseline) | MuJoCo | IK pick and place, how much position error it can take | 99-100 % up to 15 mm error, 78 % at 20 mm |
| [Learned policy vs. detector + IK](lab-pipelines-comparison) | MuJoCo | two complete pick-and-place pipelines tested on distractors, new color, new object size | BC policy 92-95 %, but 0 % on an unseen beaker size |

### Reinforcement learning

| project | sim | what it shows | key result |
|---|---|---|---|
| [Reach with PPO: UR7e vs. Panda](reach-mujoco-ppo) | MuJoCo | the same reach env and PPO settings on a 6- and a 7-joint arm | both 100 % success; median error UR7e 2.9 mm, Panda 6.6 mm |
| [Reach with PPO on GPU](ur7e-reach-isaaclab) | Isaac Lab | GPU-parallel RL with rsl_rl | 100 % success, median error 3.8 mm, 15 min training |
| [Beaker lift with RL](ur7e-beaker-lift-isaaclab) | Isaac Lab | reward design for grasping and lifting a beaker without tipping it | 99.4 % success, median 1.1 mm from the goal, 41 min training |
| [Pick and place with RL](ur7e-pick-place-isaaclab) | Isaac Lab | placing upright and releasing | 98.6 % success, median 6.9 mm from the spot, 59 min training |
| [Pick and place over a barrier](ur7e-obstacle-pick-place-isaaclab) | Isaac Lab | mobile cart with wrist and stand camera, training in stages | 99.2 % success without touching the barrier, but 1.06 m/s instead of the planned 0.5 m/s |
| [Side grasp, 500 ml beaker](ur7e-side-grasp-isaaclab) | Isaac Lab | horizontal gripper, speed limit in the controller, barrier | 97.5 % success, 0.31 m/s |
| [Pouring 100 ml](ur7e-pouring-isaaclab) | Isaac Lab | two beakers with beads as liquid, training in stages, last part learned from a rule | 80 to 83 % success, 87 % within 10 ml |
| [Robustness study](beaker-lift-robustness) | Isaac Lab | domain randomization vs. heavier, slippery beakers and noisy positions | 95.6 % instead of 75.8 % success with 2 cm position noise |

### Imitation learning and deployment

| project | sim | what it shows | key result |
|---|---|---|---|
| [Demo recording](mujoco-demo-recording) | MuJoCo | keyboard teleoperation and a scripted expert for demonstrations | 200/200 scripted demos successful |
| [Imitation learning](beaker-lift-imitation) | MuJoCo | behavior cloning vs. action chunking, success vs. number of demos | both 100 % from 100 demos, chunking no gain here |
| [Policy on URSim](ur-policy-to-ursim) | URSim | running the trained reach policy through ur_rtde, the real robot's interface | 1.9 mm and 3.0 mm in the simulated-robot dry run |

**About the results.** Every number in this repository comes from a run I did,
and each project README says how to reproduce it. The MuJoCo projects ran on a
4-core CPU (Linux, Python 3.13, MuJoCo 4.1). The Isaac Lab projects were
trained and tested on my PC with an RTX 4060 Ti (8 GB, Windows 11), up to 4096
environments in parallel, one training seed per policy.

## Robots

| | UR7e + Robotiq 2F-140 | Franka Emika Panda |
|---|---|---|
| Arm joints | 6 | 7 |
| Reach | 850 mm | 855 mm |
| Gripper stroke | 140 mm, linkage | 80 mm, parallel fingers |
| MuJoCo model | Menagerie UR5e (same DH and masses as the UR7e) with exact DH values + robosuite 2F-140 | Menagerie Panda |
| Isaac Lab model | Isaac Sim UR5e USD + the 2F-140 from the UR10e asset, joined by a script | - |

## Repository layout

```
.
├── ur7e-mujoco-scene/          UR7e + 2F-140 MuJoCo model, IK, scene      (base for most MuJoCo projects)
├── franka-mujoco-scene/        Panda MuJoCo model, IK, scene
├── mujoco-task-suite/          5 tasks x 2 robots, scripted experts, error sweep
├── reach-mujoco-ppo/           PPO reach, --robot ur7e | panda
├── ur7e-scripted-pick-baseline/
├── mujoco-demo-recording/
├── beaker-lift-imitation/
├── lab-pipelines-comparison/
├── ur-policy-to-ursim/
├── policies/                   the trained Isaac Lab policies (.pt and .onnx), Apache 2.0
├── isaaclab_ur7e/              Isaac Lab task package used by the 7 Isaac Lab projects
├── ur7e-reach-isaaclab/
├── ur7e-beaker-lift-isaaclab/
├── ur7e-pick-place-isaaclab/
├── ur7e-obstacle-pick-place-isaaclab/
├── ur7e-side-grasp-isaaclab/
├── ur7e-pouring-isaaclab/
└── beaker-lift-robustness/
```

Each project folder has its own README (goal, method, results, how to run,
limitations) and `requirements.txt`. Projects reference the robot scenes by
relative path, so keep the folders side by side.

## Setup

**MuJoCo projects** (any PC, no GPU needed). Windows PowerShell:

```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r ur7e-mujoco-scene/requirements.txt
pip install -r mujoco-task-suite/requirements.txt
python mujoco-task-suite/run_suite.py --episodes 10
```

Linux / macOS: `python3 -m venv .venv && source .venv/bin/activate`, the rest
is the same. For rendering without a display set `MUJOCO_GL=egl`.

**Isaac Lab projects** need Isaac Sim 5.0 / Isaac Lab 2.3.2 and an NVIDIA GPU, see
[isaaclab_ur7e](isaaclab_ur7e/README.md) for the install steps (Windows).

## Tools

MuJoCo 4.1 (MjSpec, offscreen rendering), Isaac Lab 2.3.2 / Isaac Sim 5.0,
Stable-Baselines3 and rsl_rl (PPO), PyTorch, Gymnasium, ur_rtde, URSim,
OWLv2 (open-vocabulary detection), NumPy, pandas, Matplotlib.

## Credits and licenses

My code is [MIT licensed](LICENSE). The trained policies in [policies](policies) are licensed under [Apache 2.0](policies/LICENSE).
`train.py`, `play.py` and `cli_args.py` in `isaaclab_ur7e/scripts` come from Isaac Lab
([BSD-3-Clause](isaaclab_ur7e/LICENSE-IsaacLab)). Robot models keep their own licenses, with a copy next to each model:

- UR5e and Franka Emika Panda: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (BSD-3-Clause and Apache-2.0)
- Robotiq 2F-140: [robosuite](https://github.com/ARISE-Initiative/robosuite) (MIT)
- Isaac Lab robot assets are loaded from NVIDIA's asset server at run time, not stored here
