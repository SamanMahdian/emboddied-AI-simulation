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
| `UR7e-Weigh-Place-v0`, `-Look-v0`, `-Ready-v0`, `-Pour-v0`, `-Return-v0` | [ur7e-pour-and-weigh-isaaclab](../ur7e-pour-and-weigh-isaaclab) |
| `UR7e-Beaker-Lift-DR-v0` | [beaker-lift-robustness](../beaker-lift-robustness) |
| `Panda-Tube-Rack-v0` (package `lab_tasks`) | [panda-tube-rack-isaaclab](../panda-tube-rack-isaaclab) |
| `OpenArm-Handover-v0` (package `lab_tasks`) | [openarm-handover-isaaclab](../openarm-handover-isaaclab) |
| `Ridgeback-Tube-Transport-v0` (package `lab_tasks`) | [ridgeback-tube-transport-isaaclab](../ridgeback-tube-transport-isaaclab) |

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
| `ur7e_tasks/balance.py`, `weigh_scene.py`, `weigh_mdp.py` | lab balance with a working display, and the terms for pour and weigh |
| `ur7e_tasks/detector.py`, `perception.py` | finds the beakers and the balance in the ZED 2i picture, and keeps track of where they are while the robot works |
| `ur7e_tasks/weigh_skills.py`, `behavior_tree.py` | when a step is done, and the behavior tree that connects the steps |
| `ur7e_tasks/reader.py` | reads the display in the camera picture with PARSeq |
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
| `scripts/weigh_run.py` | the whole pour and weigh task, with or without cameras |
| `scripts/make_pictures.py`, `train_detector.py` | simulator pictures with labels, and training the network that finds the beakers and the balance in them |
| `scripts/weigh_eval.py` | test of one weighing step, saves the end states for the next step |
| `scripts/transfer_to_weighing.py`, `teach_pour_higher.py` | start policies for the weighing steps, and teaching the pouring 39 mm higher |
| `scripts/check_balance.py`, `get_parseq.py` | check the balance without a policy, download PARSeq |
| `scripts/evaluate_lab.py`, `scripts/record_lab.py` | test and video for the tasks in `lab_tasks` |
| `scripts/check_tube.py` | scripted tube transfer, checks the scene without a policy |
| `scripts/check_handover.py` | scripted handover between the two OpenArm arms |
| `scripts/teach_lab.py` | teaches a policy from scripted rules (`lab_tasks/*_teacher.py`) with DAgger |
| `scripts/handover_geometry.py` | search for grip directions with room between the hands, and the gap between the arms while a policy runs |
| `scripts/export_policy.py` | small policy file for publishing and an ONNX version, see [policies](../policies) |
| `scripts/set_noise.py` | changes the exploration noise of one action in a checkpoint |
| `scripts/plot_tb.py` | plots from the tensorboard logs |

## How the rewards work

Every task README has its own reward section. This part explains what they all have in common.

**Adding up.** Each step gives the weighted sum of all reward terms. Isaac Lab multiplies it by the time step of the policy
(0.02 s or 0.04 s), so a longer step doesn't change what a second is worth:

```math
r_t = \Delta t \sum_i w_i \, f_i(s_t, a_t)
```

All tables in the READMEs show $`w_i`$ and $`f_i`$. "Pays 60 per step" means the sum before the multiplication with $`\Delta t`$.

**What PPO does with it.** It doesn't maximise the reward of one step, but the discounted sum of all steps that follow:

```math
J = \mathbb{E}\Big[\sum_{k \ge 0} \gamma^k \, r_{t+k}\Big]
\qquad \text{a constant reward } r \text{ is worth } \frac{r}{1-\gamma}
```

In plain words: a reward in the far future counts less. With $`\gamma = 0.98`$ the policy looks about $`1/(1-\gamma) = 50`$ steps ahead, with 0.99 about 100.
For the slow tasks (25 steps per second) I use 0.99, that is about 4 s.

From this PPO learns with the advantage $`A_t`$: was the action better or worse than what the value network expected? The clip keeps
every update small ($`\epsilon = 0.2`$, $`\rho_t`$ = new probability of the action divided by the old one):

```math
L = \mathbb{E}\big[\min\big(\rho_t A_t,\ \mathrm{clip}(\rho_t,\, 1-\epsilon,\, 1+\epsilon)\, A_t\big)\big]
```

### The building blocks

| block | formula | in plain words |
|---|---|---|
| getting close | $`1 - \tanh(d/\sigma)`$ | 1 at the goal, 0 far away. $`\sigma`$ sets the range: large = pulls from far away, small = precise at the end |
| same pay per centimetre | $`1 - d/d_{max}`$, not below 0 | a constant pull, also far away |
| ramp | $`\mathrm{clip}(x/x_0,\, 0,\, 1)`$ | grows evenly and stops at 1, so more than needed doesn't pay |
| upright factor | $`u = \mathrm{clip}((\cos\theta - 0.8)/0.2,\, 0,\, 1)`$ | 1 upright, 0 from 37 deg tilt on |
| memory | $`m = 1`$ once the object was really up in this episode | no pay for pushing it over the table |
| smoothness | $`-\lVert a_t - a_{t-1} \rVert^2`$ | jerky commands cost something |

**Why two or three ranges for the same distance.** The pull of a reward is its slope:

```math
\frac{d}{dd}\big(1 - \tanh(d/\sigma)\big) = -\frac{1}{\sigma}\,\frac{1}{\cosh^2(d/\sigma)}
```

| distance | $`\sigma`$ = 0.3 m | $`\sigma`$ = 0.1 m | $`\sigma`$ = 0.05 m |
|---|---|---|---|
| 48 cm | 0.08 | 0.00 | 0.00 |
| 20 cm | 0.42 | 0.04 | 0.00 |
| 10 cm | 0.68 | 0.24 | 0.04 |
| 5 cm | 0.84 | 0.54 | 0.24 |
| 1 cm | 0.97 | 0.90 | 0.80 |

A wide one alone hardly cares about the last centimetre (0.97 or 1.0), a narrow one alone is flat from far away. Together they cover the whole way.

### The four rules behind all rewards

1. **The next stage has to pay more than waiting in this one.** Rewards are paid on every step, so a policy that waits collects them too. I add up
   what each stage pays and check that the numbers only go up.
2. **Multiply by a condition instead of subtracting a penalty.** A penalty has a price, and a policy pays it if the rest is worth
   more. A factor that becomes 0 leaves nothing to win.
3. **Pay the first small step too.** PPO finds things by trying at random. A reward only for the finished result is never found.
4. **Cap everything that comes from the physics.** One simulation glitch in a squared term can ruin the value network for all robots.

For these rules I paid with failed runs, see the [training notes](TRAINING_NOTES.md).

### When there is no useful reward

The [handover](../openarm-handover-isaaclab) and the [mobile robot](../ridgeback-tube-transport-isaaclab) don't learn from a reward. They copy a scripted teacher (DAgger).
The policy $`\pi_\theta`$ acts, the teacher $`\pi^*`$ says what would have been right, and the difference is made smaller:

```math
\min_\theta \ \frac{1}{N}\sum_{n=1}^{N} \lVert \pi_\theta(o_n) - \pi^*(s_n) \rVert^2
```

## Notes for an 8 GB GPU
- always train with `--headless`
- `--num_envs 4096` needs about 3.8 GB for all tasks here, about 75,000 to 85,000 steps per second on my RTX 4060 Ti
- record videos only with `play.py --video`, not during training
