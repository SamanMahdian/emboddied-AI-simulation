# Embodied AI simulation: robot manipulation with a UR7e and a Franka Panda

Robot learning projects in **NVIDIA Isaac Lab** and **MuJoCo**, built around a **Universal Robots UR7e** with a
**Robotiq 2F-140** gripper and a **Franka Emika Panda**. They cover the whole path of a manipulation skill: robot
model and scripted baselines, reinforcement learning, imitation learning, robustness tests, and running a policy
through the real robot interface (ur_rtde / URSim).

**Saman Mahdian** · M.Sc. Information Engineering, master thesis on Vision-Language-Action models for manipulation
on a real UR7e · [Website](https://samanmahdian.github.io) · [LinkedIn](https://www.linkedin.com/in/saman-mahdian)

Everything here is my own work, built from scratch with public robot models. No company code, data or results.

<table>
<tr>
<td width="50%"><img src="ur7e-pick-place-isaaclab/media/pick_place.gif" width="100%"><br><b>Pick and place a glass beaker (RL)</b><br>98.6 % success, median 6.9 mm from the spot</td>
<td width="50%"><img src="ur7e-pouring-isaaclab/media/views.gif" width="100%"><br><b>Pouring 100 ml (staged PPO + DAgger)</b><br>80 to 83 % success, 87 % within 10 ml</td>
</tr>
<tr>
<td><img src="ur7e-beaker-lift-isaaclab/media/lift.gif" width="100%"><br><b>Beaker lift + domain randomization</b><br>95.6 % instead of 75.8 % under 2 cm position noise</td>
<td><img src="mujoco-task-suite/media/tasks_ur7e.gif" width="100%"><br><b>Task suite: UR7e vs. Panda</b><br>5 tasks, 5,000 episodes, perception-error sweep</td>
</tr>
</table>

## Highlights

- **15 policies trained in Isaac Lab** on my own RTX 4060 Ti (up to 4096 parallel environments), each evaluated
  on 1000 episodes. The trained policies are in [policies](policies) (`.pt` and `.onnx`).
- **From single skills to a whole task.** In [pour and weigh](ur7e-pour-and-weigh-isaaclab) five policies work one after the other. The README shows why good
  single steps first gave a bad chain (11 % of the runs), and how it got to 64 %. A keypoint
  network, trained on simulator pictures, finds the beakers and the balance, so the positions don't come from the simulator anymore.
- **Failures are documented, not hidden.** Seven training failures (tilted carrying, sliding instead of lifting,
  hovering, never releasing, physics glitches, a broken gripper asset, domain randomization making things worse),
  each with a before/after video, the cause and the fix: [TRAINING_NOTES.md](isaaclab_ur7e/TRAINING_NOTES.md).
- **Every reward explained**, as formulas and in plain words, in the README of each project. Start with
  [how the rewards work](isaaclab_ur7e/README.md#how-the-rewards-work).
- **Honest limits.** Each project README has a limitations section, e.g. the barrier policy reaches 1.06 m/s instead
  of the planned 0.5 m/s, and the learned pick-and-place policy fails completely on an unseen beaker size.
- **Reproducible.** Every number comes from a run I did; each README has the exact commands, and the raw results
  (CSV/JSON) are committed where the project produces them.

## Projects

### Reinforcement learning in Isaac Lab (UR7e + Robotiq 2F-140, rsl_rl PPO)

| project | what it shows | result (1000 episodes) |
|---|---|---|
| [Reach](ur7e-reach-isaaclab) | GPU-parallel PPO, the Isaac Lab twin of the MuJoCo reach | 100 %, median error 3.8 mm, 15 min training |
| [Beaker lift](ur7e-beaker-lift-isaaclab) | reward design for lifting a beaker without tipping it | 99.4 %, 1.1 mm from the goal, 41 min |
| [Pick and place](ur7e-pick-place-isaaclab) | placing upright and releasing | 98.6 %, 6.9 mm from the spot, 59 min |
| [Pick and place over a barrier](ur7e-obstacle-pick-place-isaaclab) | mobile cart, wrist + stand camera, staged training | 99.2 %, barrier never touched, but 1.06 m/s |
| [Side grasp, 500 ml beaker](ur7e-side-grasp-isaaclab) | horizontal grasp, speed limit in the controller | 97.5 %, top speed 0.31 m/s |
| [Pouring 100 ml](ur7e-pouring-isaaclab) | beads as liquid, staged PPO, stop timing learned with DAgger | 79.9 % / 83.2 % in two tests, 87 % within 10 ml |
| [Pour and weigh](ur7e-pour-and-weigh-isaaclab) | five policies and a behavior tree. The robot finds the beakers with a ZED 2i, reads a lab balance with its wrist camera and checks its own pouring | 73 % of 400 complete runs within 10 g of 100 g, 64 % also without losing a bead |
| [Robustness study](beaker-lift-robustness) | domain randomization vs. heavier, slippery beakers and noisy positions | 95.6 % instead of 75.8 % with 2 cm noise |

### Isaac Lab, other robots

| project | what it shows | result (1000 episodes) |
|---|---|---|
| [Test tube into a rack](panda-tube-rack-isaaclab) | Franka Panda, insertion with 1.7 mm of room, straight-line control | 99.3 % / 99.7 % in two tests, 0.19 m/s |
| [Handover between two arms](openarm-handover-isaaclab) | OpenArm, two arms, scripted teacher + DAgger, collision check on the meshes | 100 % in two tests, arms at least 10.5 mm apart |
| [Tube transport between benches](ridgeback-tube-transport-isaaclab) | Ridgeback + Panda, mobile base and arm in one policy, scripted teacher + DAgger | 100 % in two tests, 16 s per transport |

Shared task package: [isaaclab_ur7e](isaaclab_ur7e) (robot config, scenes, MDP terms, custom actions, training and
evaluation scripts).

### MuJoCo: models, scripted baselines, RL and imitation learning (CPU)

| project | what it shows | result |
|---|---|---|
| [UR7e + 2F-140 scene](ur7e-mujoco-scene) | arm and gripper merged from two public sources, checked against UR's DH table, IK | used by all UR7e MuJoCo projects |
| [Franka Panda scene](franka-mujoco-scene) | 7-joint IK with null-space posture control | IK median error 0.04 mm over 500 targets |
| [Task suite: UR7e vs. Panda](mujoco-task-suite) | lift, push, stack, drawer, bin with the same code on both robots, perception-error sweep | 5,000 episodes; grasping tolerates 20 mm error, stacking breaks above 5 mm |
| [Scripted pick baseline](ur7e-scripted-pick-baseline) | IK pick and place under position error | 99-100 % up to 15 mm error, 78 % at 20 mm |
| [Reach with PPO: 6 vs. 7 joints](reach-mujoco-ppo) | same env and PPO settings on UR7e and Panda | both 100 %; median error 2.9 mm vs. 6.6 mm |
| [Demo recording](mujoco-demo-recording) | keyboard teleoperation and a scripted expert | 200/200 scripted demos successful |
| [Imitation learning](beaker-lift-imitation) | behavior cloning vs. action chunking, 5 dataset sizes x 3 seeds | both 100 % from 100 demos; chunking no gain on scripted data |
| [Learned policy vs. detector + IK](lab-pipelines-comparison) | two pick-and-place pipelines on distractors, a new color, a new size | BC 92-95 %, 0 % on an unseen beaker size (detector column uses ground-truth boxes so far, OWLv2 run pending) |
| [Policy on URSim](ur-policy-to-ursim) | reach policy through ur_rtde `servoJ` with safety checks | 1.9 mm and 3.0 mm in the dry run; URSim run pending |

## Robots

| | UR7e + Robotiq 2F-140 | Franka Emika Panda |
|---|---|---|
| Arm joints | 6 | 7 |
| Reach | 850 mm | 855 mm |
| Gripper | 140 mm stroke, linkage | 80 mm stroke, parallel fingers |
| MuJoCo model | Menagerie UR5e (same DH and masses as the UR7e) with exact DH values + robosuite 2F-140 | Menagerie Panda |
| Isaac Lab model | Isaac Sim UR5e USD + the 2F-140 from the UR10e asset, joined by a script | Isaac Lab asset, also on a Ridgeback base |

In Isaac Lab there are two more robots, both from the Isaac Lab assets: the two-arm **OpenArm** and a **Clearpath Ridgeback** mobile base with a Panda.

## Quick start

**MuJoCo projects** (any PC, no GPU). Windows PowerShell:

```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r ur7e-mujoco-scene/requirements.txt -r mujoco-task-suite/requirements.txt
python mujoco-task-suite/run_suite.py --episodes 10
```

Linux / macOS: `python3 -m venv .venv && source .venv/bin/activate`, the rest is the same. Without a display set
`MUJOCO_GL=egl`.

**Isaac Lab projects** need Isaac Sim 5.0 / Isaac Lab 2.3.2 and an NVIDIA GPU. Install steps are in
[isaaclab_ur7e](isaaclab_ur7e/README.md). To evaluate a trained policy without training:

```
python isaaclab_ur7e/scripts/evaluate.py --task UR7e-Beaker-PickPlace-v0 --checkpoint policies/ur7e_pick_place.pt --headless
```

## Repository layout

```
.
├── isaaclab_ur7e/                  Isaac Lab task package and scripts (train, play, evaluate)
├── policies/                       trained Isaac Lab policies (.pt, .onnx), Apache 2.0
├── ur7e-reach-isaaclab/            ┐
├── ur7e-beaker-lift-isaaclab/      │
├── ur7e-pick-place-isaaclab/       │ Isaac Lab projects (README, media, results)
├── ur7e-obstacle-pick-place-isaaclab/
├── ur7e-side-grasp-isaaclab/       │
├── ur7e-pouring-isaaclab/          │
├── ur7e-pour-and-weigh-isaaclab/   │
├── beaker-lift-robustness/         ┘
├── ur7e-mujoco-scene/              UR7e + 2F-140 MuJoCo model, IK (base for the MuJoCo projects)
├── franka-mujoco-scene/            Panda MuJoCo model, IK
├── mujoco-task-suite/              5 tasks x 2 robots, scripted experts, error sweep
├── reach-mujoco-ppo/               PPO reach, --robot ur7e | panda
├── ur7e-scripted-pick-baseline/
├── mujoco-demo-recording/
├── beaker-lift-imitation/
├── lab-pipelines-comparison/
└── ur-policy-to-ursim/
```

Each project folder has its own README (goal, method, results, how to run, limitations). Projects reference the
robot scenes by relative path, so keep the folders side by side.

## Tools

Isaac Lab 2.3.2 / Isaac Sim 5.0, MuJoCo (MjSpec, offscreen rendering), rsl_rl and Stable-Baselines3 (PPO), PyTorch,
Gymnasium, ONNX, ur_rtde, URSim, NumPy, pandas, Matplotlib.

## About the results

The MuJoCo projects ran on a 4-core CPU. The Isaac Lab projects were trained and tested on an RTX 4060 Ti (8 GB,
Windows 11), one training seed per policy. All results are from simulation; none of these policies has run on a
real robot.

## Credits and licenses

My code is [MIT licensed](LICENSE). The trained policies in [policies](policies) are [Apache 2.0](policies/LICENSE).
`train.py`, `play.py` and `cli_args.py` in `isaaclab_ur7e/scripts` come from Isaac Lab
([BSD-3-Clause](isaaclab_ur7e/LICENSE-IsaacLab)). Robot models keep their own licenses, with a copy next to each model:

- UR5e and Franka Emika Panda: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (BSD-3-Clause and Apache-2.0)
- [PARSeq](https://github.com/baudm/parseq) (Apache-2.0) reads the display of the balance, it is downloaded by a script and not stored here
- Robotiq 2F-140: [robosuite](https://github.com/ARISE-Initiative/robosuite) (MIT)
- Isaac Lab robot assets are loaded from NVIDIA's asset server at run time, not stored here
