# Side grasp with a 500 ml beaker, slow and smooth (UR7e, Isaac Lab)

Follow-up to the [barrier project](../ur7e-obstacle-pick-place-isaaclab). There the robot moved at 1.06 m/s, much too
fast next to people and glass. Here the speed limit is part of the controller, and the gripper comes
horizontally from the side. Task code: [isaaclab_ur7e](../isaaclab_ur7e) (`UR7e-Beaker-Side-v0`).

![views](media/views.gif)

**At a glance**

| | |
|---|---|
| Goal | grasp a 500 ml beaker from the side, carry it over a 12 cm barrier, put it down upright |
| Method | PPO from zero, barrier rises during the training, speed and acceleration limited in the action |
| Stack | Isaac Lab 2.3.2, rsl_rl PPO |
| Result | 97.5 % success over 1000 episodes, barrier never touched, top speed 0.31 m/s |

## What's different

| | barrier project | here |
|---|---|---|
| beaker | 70 mm, 0.1 kg | 500 ml low form, 86.5 x 120.5 mm, 0.16 kg |
| gripper | points down | horizontal, wrist camera on top |
| speed limit | penalty in the reward | in the controller |
| barrier | 50 cm long | 33 cm long. With the long one the wrist hit it while grasping |
| barrier contact | ends the episode in stage 2 | ends the episode from the start |

**Speed limit** ([actions.py](../isaaclab_ur7e/ur7e_tasks/actions.py)): the policy still sends joint targets. On every simulation step
the action limits each joint to 0.8 rad/s and 2 rad/s², and then scales all joints down so that the point
between the fingertips stays under 0.25 m/s. For that it uses the Jacobian of the arm.

**Beaker:** the glass model is only for the pictures ([build_beaker_usd.py](../isaaclab_ur7e/scripts/build_beaker_usd.py)). The physics uses a solid
cylinder with the diameter of the glass wall.

## Reward

The stages are those of [pick and place](../ur7e-pick-place-isaaclab#reward) (lower 45, release 20, placed 30, the same formulas). New is that everything up to the
carrying needs a **level gripper**:

```math
v = \mathrm{clip}\Big(\frac{\sqrt{1-s^2}-0.8}{0.2},\,0,\,1\Big), \qquad s = \max(|t_z|,\ |f_z|)
```

$`t_z`$ = vertical part of the gripper direction, $`f_z`$ = vertical part of the line between the two fingers. So $`v = 1`$ means horizontal with both fingers at the same
height, and $`v = 0`$ from 37 deg on.

```math
r_{reach} = \frac{1+v}{2}\Big[\big(1-\tanh\tfrac{d}{0.2}\big) + 2\,\big(1-\tanh\tfrac{d}{0.05}\big)\Big], \qquad
r_{close} = 2\,[\,d<0.03\,]\,u\,v\,\mathrm{clip}\big(\tfrac{q}{q_b},0,1\big)
```

```math
r_{carry} = 15\,L\,v \;+\; 25\,L\,v\,\max\Big(0,\,1-\frac{e}{0.6}\Big) \;+\; 10\,L\,v\,\big(1-\tanh\tfrac{e}{0.1}\big)
```

Here $`d`$ is the distance to the grasp point, 7 cm above the bottom of the beaker. $`L`$ is the lift factor with 16 cm, $`e`$ the horizontal distance to the spot.

| part | in plain words | why |
|---|---|---|
| level factor $`v`$ | gripper horizontal | without it nothing in the reward asks for a grasp from the side. A tilted gripper earns nothing for closing and carrying |
| half of the reaching without $`v`$ | getting close pays a bit, also when tilted | otherwise the first steps of the training would give nothing at all |
| grasp point at 7 cm | not lower | lower, the wrist gets close to the table |
| $`\sigma`$ = 0.2 m instead of 0.1 m | a longer pull to the beaker | the arm is slow, so the way there takes more steps |
| 25 · (1 - e/0.6) | every centimetre towards the spot pays the same | see below |
| barrier contact | no term, it ends the episode | worked better than a penalty in the [barrier project](../ur7e-obstacle-pick-place-isaaclab#reward) |
| speed | no term, the controller limits it | a penalty only made it a bit slower there |

**Why a straight line instead of tanh for carrying.** At the start the spot is about 48 cm away. The pull of each version there, per metre:

```math
10\cdot\frac{1}{0.3\,\cosh^2(0.48/0.3)} \approx 5 \qquad\text{and}\qquad \frac{25}{0.6} \approx 42
```

With the first one the slow arm gained almost nothing in one step, and it held the beaker up for 300 iterations without moving. The second one pulls about 8 times stronger there.

**Check of the stages** (pay per step, ideal case):

| stage | pays |
|---|---|
| closed around the beaker on the table | 5 |
| held 5 cm over the spot | 73 |
| standing on the spot, gripper closed | 100 |
| gripper open, placed | 148 |

I also changed $`\gamma`$ from 0.98 to 0.99, because the slow arm needs more steps until a reward comes.

More about the parts they all share: [how the rewards work](../isaaclab_ur7e/README.md#how-the-rewards-work).

## Results

1000 episodes, 250 envs, two seeds:

| | seed 123 | seed 7 |
|---|---|---|
| success (placed and never touched the barrier) | 98.0 % | 97.5 % |
| barrier touched (> 1 N) | 0.0 % | 0.0 % |
| distance to the spot, median | 8.4 mm | 8.7 mm |
| beaker tipped over | 0.0 % | 0.5 % |
| top gripper speed, median | 0.31 m/s | 0.31 m/s |
| gap between beaker and barrier, median | 24 mm | 25 mm |
| largest beaker tilt while carrying, median | not measured | 24 deg |

| | |
|---|---|
| GPU / num_envs | RTX 4060 Ti (8 GB) / 4096 |
| training time | 30 min for the first run, 87 min for the second |

![training](media/training.png)

## What went wrong first

In my first run the robot grasped and lifted the beaker, and then just held it up for 300 iterations. The reward for
carrying used `1 - tanh(distance / 0.3)`, which is nearly flat 48 cm away from the spot. The fast robot in the
older projects got through that flat part quickly, the slow one didn't. Now every centimetre pays the same.
I continued from iteration 650 with the new reward.

## Run

From the repo root, after installing [isaaclab_ur7e](../isaaclab_ur7e). With a newer NVIDIA
driver add `--kit_args=--/app/vulkan=false`, see there.

```
python isaaclab_ur7e/scripts/build_beaker_usd.py --headless
python isaaclab_ur7e/scripts/train.py --task UR7e-Beaker-Side-v0 --headless --num_envs 4096
python isaaclab_ur7e/scripts/evaluate.py --task UR7e-Beaker-Side-v0 --checkpoint logs/rsl_rl/ur7e_beaker_side/<run>/model_2999.pt --headless
python isaaclab_ur7e/scripts/record_views.py --task UR7e-Beaker-Side-Play-v0 --checkpoint logs/rsl_rl/ur7e_beaker_side/<run>/model_2999.pt --steps 399 --out videos --headless
```

The beaker model is only needed for the videos.

## Limitations

- The beaker tilts by up to 24 deg (median) while it is carried. Fine for an empty beaker, not for a full one.
- The top speed is a bit over the 0.25 m/s limit, because the limit applies to the target and not to the real joint speed.
- My policy comes from two runs (650 + 2200 iterations, the barrier rose from iteration 700 to 1300 of the second one). I
  haven't tested one run from zero with the final reward.
- Less accurate than the fast version (8.4 instead of 2.3 mm).
- The policy gets the exact beaker position from the simulation, not from the cameras.
