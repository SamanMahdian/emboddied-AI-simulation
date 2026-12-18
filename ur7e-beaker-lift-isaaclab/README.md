# Beaker lift with RL (UR7e, Isaac Lab)

The main project: the UR7e with a Robotiq 2F-140 grasps a 250 ml beaker from
a random spot on the table and lifts it to a goal point in the air, without
tipping it. I worked on this kind of task during my internship. This is a
rebuild from scratch with public assets only.
Task code: [isaaclab_ur7e](../isaaclab_ur7e) (`UR7e-Beaker-Lift-v0`).

<img src="media/lift.gif" width="60%">

**At a glance**

| | |
|---|---|
| Goal | grasp a 250 ml beaker and lift it to a goal without tipping |
| Stack | Isaac Lab 2.3.2, rsl_rl PPO (`UR7e-Beaker-Lift-v0`) |
| Focus | reward design for reaching, grasping, lifting and staying upright |
| Result | 99.4 % success over 1000 episodes, trained in 41 min on an RTX 4060 Ti |

## Setup

| | |
|---|---|
| beaker | cylinder, 70 mm diameter, 95 mm tall, 0.1 kg, friction 0.8 |
| start | x 0.40-0.60 m, y -0.05-0.25 m on the table |
| goal | x 0.40-0.60 m, y -0.20-0.20 m, z 0.20-0.35 m |
| observation | arm joint pos/vel, gripper angle, TCP position, beaker position, goal, last action |
| action | 6 joint targets + gripper open/close |
| episode | 6 s at 50 Hz |
| algorithm | rsl_rl PPO, MLP 256-128-64, 1500 iterations |

### Reward

```math
r = r_{reach} + 2\,c + 15\,\ell + 16\,\ell\,\big(1-\tanh\tfrac{g}{0.3}\big) + 10\,\ell\,\big(1-\tanh\tfrac{g}{0.1}\big) - 2\,(1-\cos\theta) - r_{smooth}
```

with

```math
\ell = \mathrm{clip}\Big(\frac{h}{0.04}, 0, 1\Big)\, u, \qquad
u = \mathrm{clip}\Big(\frac{\cos\theta - 0.8}{0.2}, 0, 1\Big), \qquad
c = [\,d < 0.03\,]\; u\; \mathrm{clip}\Big(\frac{q}{q_b}, 0, 1\Big)
```

$`d`$ = TCP to beaker, $`g`$ = beaker to goal, $`h`$ = beaker height above the table (all in m), $`\theta`$ = tilt of the beaker, $`q`$ = gripper
angle, $`q_b`$ = gripper angle when it touches the beaker.

| term | weight | in plain words | why |
|---|---|---|---|
| $`1-\tanh(d/0.1)`$ | 1 | get to the beaker | nothing else can happen before |
| $`1-\tanh(d/0.05)`$ | 2 | get it all the way between the fingers | 3 cm beside it is not a grasp |
| $`\max(0, -t_z)`$ | 0.1 | gripper points down | approach from above |
| closing $`c`$ | 2 | close, but only with the beaker between the fingers | closing takes about 15 steps in a row, random actions rarely get there |
| lifted $`\ell`$ | 15 | height, full from 4 cm on | the big step. It grows from 0, so the first millimetres already pay |
| goal, $`\sigma`$ = 0.3 m | 16 | carry it to the goal | pulls from far away |
| goal, $`\sigma`$ = 0.1 m | 10 | be precise at the end | the wide one is almost flat there |
| $`1-\cos\theta`$ | -2 | don't tilt | a real beaker would spill |
| action change, joint speed | -1e-4, later -0.01 | smooth motion | weak at first, so it dares to try things. Stronger after 15000 steps |

**Why the goal terms are multiplied by $`\ell`$.** On the table $`\ell = 0`$, so pushing the beaker towards the goal pays nothing. Tilted more than 37 deg
$`u = 0`$, and then lifting and carrying pay nothing either. My first version only had the tilt penalty of -2. Lifting paid over 20, so the
policy carried the beaker at 45 deg and accepted the penalty.

**Check of the stages** (pay per step, ideal case):

| stage | pays |
|---|---|
| closed around the beaker on the table | 5.1 |
| lifted 4 cm, goal 30 cm away | 24 |
| at the goal | 46.1 |

Each stage pays clearly more than the one before, so waiting is never the best choice. The episode ends if the beaker tips over more than 60 deg,
and then all later rewards are gone.

More about the parts they all share: [how the rewards work](../isaaclab_ur7e/README.md#how-the-rewards-work).

### What didn't work at first

My first reward (reach, lifted yes/no, two goal terms, tilt) only got to 1.8 %
success: the arm lifted the beaker but stopped about 11 cm from the goal. Changes
that fixed it:

- **Gripper model.** The linkage of the 2F-140 came apart during training. The fingers now
  follow the driven joint with mimic joints (see [isaaclab_ur7e](../isaaclab_ur7e)).
- **Tilt inside the lift reward.** With only the tilt penalty the policy wedged the beaker in
  and carried it at 45 degrees.
- **Gradual lift reward**, so the first millimetres already pay, and the closing reward.
- **PPO settings**: observation normalization, lower starting noise (0.5) and entropy 0.004.

## Run

From the repo root, after installing [isaaclab_ur7e](../isaaclab_ur7e). With a newer NVIDIA
driver add `--kit_args=--/app/vulkan=false`, see there.

```
python isaaclab_ur7e/scripts/train.py --task UR7e-Beaker-Lift-v0 --headless --num_envs 4096
python isaaclab_ur7e/scripts/play.py --task UR7e-Beaker-Lift-Play-v0 --video --video_length 300
python isaaclab_ur7e/scripts/evaluate.py --task UR7e-Beaker-Lift-v0 --checkpoint logs/rsl_rl/ur7e_beaker_lift/<run>/model_1499.pt --headless
python isaaclab_ur7e/scripts/plot_tb.py logs/rsl_rl/ur7e_beaker_lift/<run> --tags Train/mean_reward Episode_Reward/lifted Episode_Reward/goal_tracking --out ur7e-beaker-lift-isaaclab/media/training.png
```

## Results

| | |
|---|---|
| GPU / num_envs | RTX 4060 Ti (8 GB) / 4096 |
| training time | 41 min (1500 iterations, one seed) |
| success, 1000 episodes | 99.4 % |
| distance to the goal at the end | median 1.1 mm, 90 % below 1.9 mm |
| beaker tipped over | 0.1 % |

Success = at the end of the episode the beaker is more than 10 cm up, within 3 cm
of the goal and upright (tilt below 18 degrees). The policy was trained before a small gripper model fix and
tested again after it, see the [training notes](../isaaclab_ur7e/TRAINING_NOTES.md).

![training](media/training.png)

Compare with the scripted baseline in
[ur7e-scripted-pick-baseline](../ur7e-scripted-pick-baseline).
