# Reach with PPO: UR7e vs. Franka Panda (MuJoCo + Stable-Baselines3)

The simplest RL task for an arm: move the gripper TCP to a random point above
the table and keep the tool pointing down. The environment takes the robot as
a parameter, so the **same task, reward and PPO settings** run on a 6-joint
UR7e and a 7-joint Franka Panda. The GPU version for the UR7e is
[ur7e-reach-isaaclab](../ur7e-reach-isaaclab), and the UR7e policy is the one
that runs on URSim in [ur-policy-to-ursim](../ur-policy-to-ursim).

<p>
<img src="media/reach_ur7e.gif" width="45%">
<img src="media/reach_panda.gif" width="45%">
</p>

**At a glance**

| | |
|---|---|
| Goal | learn joint-space reaching with tool orientation, compare a 6- and a 7-joint arm |
| Algorithm | PPO (Stable-Baselines3), MLP 128x128, 4 parallel envs, 1M steps, seed 0 |
| Key result | both 100 % success on 100 unseen goals; UR7e 2.9 mm, Panda 6.6 mm median final error |
| Training | both above 90 % success after 160-180k steps |

## Environment

| | |
|---|---|
| robots | UR7e + 2F-140 from [ur7e-mujoco-scene](../ur7e-mujoco-scene), Panda from [franka-mujoco-scene](../franka-mujoco-scene) |
| observation | joint angles (rel. to home), joint velocities, TCP xyz, goal xyz, goal - TCP: 21 values (UR7e), 23 (Panda) |
| action | joint target change per joint, max 0.05 rad per step: 6 (UR7e), 7 (Panda) |
| control | 20 Hz (physics 500 Hz), 100 steps = 5 s per episode, no early termination |
| start | home pose + uniform ±0.1 rad on every joint |
| goal range | x 0.30-0.65 m, y -0.30-0.30 m, z 0.10-0.40 m (same for both) |
| reward | -distance - 0.1 * tool tilt [rad] - 0.01 * \|action\|², +0.5 when within 2 cm |
| success | TCP within 2 cm of the goal at the end of the episode |

PPO settings (`train.py`): `n_steps` 256 per env, batch 512, 10 epochs,
learning rate 3e-4, γ 0.98, GAE λ 0.95, no entropy bonus.

## Reward

```math
r = -d \;-\; 0.1\,\varphi \;-\; 0.01\,\lVert a \rVert^2 \;+\; 0.5\,[\,d < 0.02\,]
```

$`d`$ = distance from the TCP to the goal in m, $`\varphi`$ = angle between the tool and straight down in rad, $`a`$ = the action (-1 to 1 per joint).
The bracket is 1 when the condition is true, otherwise 0.

| term | in plain words | why |
|---|---|---|
| $`-d`$ | every centimetre closer is worth the same | a clear direction from everywhere. A reward only for arriving would almost never be found by random motion |
| $`-0.1\,\varphi`$ | keep the tool pointing down | the later tasks grasp from above. 10 deg tilt costs as much as 1.7 cm distance, so reaching the goal stays more important |
| $`-0.01\,\lVert a \rVert^2`$ | small motions are cheaper | less shaking at the goal. Full speed on all 6 joints costs 0.06 |
| $`+0.5`$ within 2 cm | a bonus on every step at the goal | near the goal $`-d`$ changes by millimetres only. The bonus makes arriving early and staying there worth it |

The episode doesn't end at the goal. If it did, the policy would lose the bonus of all later steps and could learn to wait just outside.

**Its weak point:** inside the 2 cm only $`-d`$ still pulls, and that is weak. This fits the final errors of 3 to 7 mm. A second, narrow
term would be the next thing to try. The [Isaac Lab version](../ur7e-reach-isaaclab) has one.

## Results

![training](media/training_compare.png)

Evaluated with the deterministic policy on 100 goals from seeds the policy
never saw in training (`evaluate.py`, seeds 1000-1099):

| metric | UR7e | Panda |
|---|---|---|
| success (< 2 cm at the end) | 100 % | 100 % |
| final distance, median | 2.9 mm | 6.6 mm |
| final distance, 90th percentile | 4.7 mm | 10.4 mm |
| tool tilt at the end, mean | 1.3° | 1.1° |
| time to first reach the goal, median | 0.45 s | 0.50 s |
| training steps to 90 % success | 159k | 181k |

### What I take from it

- **The same setup transfers without tuning.** Nothing was changed for the
  Panda except the model file; it learned the task in about the same number
  of steps.
- **The Panda ends about twice as far from the goal** (6.6 vs. 2.9 mm median).
  Both are well inside the 2 cm success radius, which is all the reward really
  asks for: within 2 cm the bonus is flat and the remaining distance penalty is
  tiny. My guess is that the extra joint makes the last few millimetres harder
  to settle (a redundant arm has more ways to make small corrections that cancel
  out), but I haven't tested that. A shaped bonus (e.g. `exp(-d / 5 mm)`) would be
  the first thing to try for better precision.
- **Seven joints didn't slow learning much**: 181k vs. 159k steps to 90 %,
  from one seed each, so that difference is within what I'd expect from seed
  variation.

Note: this is one training seed per robot. Seed variance is not measured.

## Run

```
pip install -r requirements.txt
python train.py --robot ur7e            # 1M steps
python train.py --robot panda
python evaluate.py runs/ur7e_ppo_seed0/policy.zip --robot ur7e
python evaluate.py runs/panda_ppo_seed0/policy.zip --robot panda
python plot_compare.py runs/ur7e_ppo_seed0 runs/panda_ppo_seed0
```

Training the Panda took 7 min on a 4-core CPU. Trained policies are not in
git (`runs/` is ignored); training reproduces them.

## Files

| file | what it does |
|---|---|
| `reach_env.py` | Gymnasium env, `ReachEnv(robot="ur7e" or "panda")` |
| `train.py` | PPO training, TensorBoard logs in `runs/<robot>_ppo_seed<N>` |
| `evaluate.py` | 100-goal evaluation and GIF |
| `plot_training.py`, `plot_compare.py` | training curves for one or both robots |

## Design choices

- The reward has a small tool tilt term. Distance alone doesn't care how the
  gripper is oriented, and a tilted gripper is useless for grasping later.
- Actions are joint *changes* (like jogging), not absolute joint targets, so
  a random early policy can't make the arm jump.
- Episodes don't end on success, so the policy also has to stay at the goal.

## Next steps

- 3+ seeds per robot to get error bars
- precision-shaped reward and its effect on the final error for both arms
- train without the tilt term and compare the final tool angle
