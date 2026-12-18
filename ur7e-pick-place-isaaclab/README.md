# Beaker pick and place with RL (UR7e, Isaac Lab)

Extends the [beaker lift](../ur7e-beaker-lift-isaaclab): pick the beaker,
carry it to a spot on the other side of the table, put it down upright and
let go. Task code: [isaaclab_ur7e](../isaaclab_ur7e) (`UR7e-Beaker-PickPlace-v0`).

<img src="media/pick_place.gif" width="60%">

**At a glance**

| | |
|---|---|
| Goal | pick the beaker, place it upright on a target spot and release |
| Stack | Isaac Lab 2.3.2, rsl_rl PPO (`UR7e-Beaker-PickPlace-v0`) |
| Result | 98.6 % success over 1000 episodes, trained in 59 min on an RTX 4060 Ti |

## What's different from the lift

| | |
|---|---|
| beaker start | x 0.40-0.60 m, y 0.05-0.20 m |
| target spot | x 0.40-0.60 m, y -0.30 to -0.10 m, on the table |
| success | at the end of the episode: beaker within 2 cm of the spot, standing on the table, upright (tilt < 18 deg), gripper open, and lifted at least 4 cm on the way |
| episode | 10 s, so the beaker also has to stay there |
| training | 2500 iterations |

### Reward

The reward is a chain of stages. Each one only starts to pay when the one before is done:

```math
\begin{aligned} r = {} & \underbrace{r_{reach} + 2\,c}_{grasp} + \underbrace{15\,L + 10\,L\,\big(1-\tanh\tfrac{e}{0.3}\big) + 10\,L\,\big(1-\tanh\tfrac{e}{0.1}\big)}_{carry} \\ & + \underbrace{45\,D\,S}_{lower} + \underbrace{20\,O\,S}_{release} + \underbrace{30\,P}_{placed} - r_{cost} \end{aligned}
```

$`d`$ = TCP to beaker, $`e`$ = horizontal distance from the beaker to the spot, $`h`$ = height of the beaker above the table (all in m), $`u`$ = upright factor (1 upright, 0 from 37 deg on),
$`m`$ = 1 once the beaker was 4 cm up in this episode, $`o`$ = how far the gripper is open (0 = on the beaker, 1 = open), $`a_g`$ = open/close output of the policy (positive = open).

**Grasp** (the same as for the [lift](../ur7e-beaker-lift-isaaclab#reward), the gripper only has to point down at the beaker):

```math
r_{reach} = \big(1-\tanh\tfrac{d}{0.1}\big) + 2\,\big(1-\tanh\tfrac{d}{0.05}\big) + 0.5\,\max(0,-t_z)\,\big(1-\tanh\tfrac{d}{0.1}\big)
```

**Lift factor.** Full from 5 cm up, or at any height within 3 cm of the spot:

```math
L = \max\Big(\mathrm{clip}\big(\tfrac{h}{0.05},0,1\big)\,u,\ \ \mathrm{clip}\big(\tfrac{0.06-e}{0.03},0,1\big)\,m\,u\Big)
```

**Over the spot, going down, letting go, done:**

```math
S = m\,u\,\big(1-\tanh\tfrac{e}{0.05}\big)
```

```math
D = 1 - 0.3\,\mathrm{clip}\big(\tfrac{h}{0.3},0,1\big) - 0.3\,\mathrm{clip}\big(\tfrac{h}{0.1},0,1\big) - 0.4\,\mathrm{clip}\big(\tfrac{h}{0.04},0,1\big)
```

```math
O = \Big(1-\mathrm{clip}\big(\tfrac{h}{0.03},0,1\big)\Big)\,\frac{o + [\,a_g \ge 0\,]}{2}, \qquad
P = [\,e<0.02,\ h<0.01,\ \cos\theta>0.95,\ \text{open},\ m=1\,]
```

**Costs:** tilt $`2\,(1-\cos\theta)`$, action change and joint speed (1e-4, later 0.01, joint speed capped at 6 rad/s), and the open/close output far from its switching point:

```math
0.2\,\max(0,\,a_g-0.2)^2 + w\,\max(0,\,-a_g-0.2)^2, \qquad w = 0.2,\ \text{after 500 iterations}\ 10
```

| part | in plain words | why it looks like this |
|---|---|---|
| grasp | go to the beaker, close around it | nothing works without it, so it comes first and pays little |
| carry $`L`$ | keep it up, bring it over the spot | near the spot $`L`$ stays 1 while the beaker goes down. Without that, going down cost the lift reward and the policy hovered |
| memory $`m`$ | only after a real lift | one policy pushed the beaker over the table to the spot |
| lower $`D`$ | lower is better, at every height | three ramps: the 30 cm one starts the descent from any height, the 4 cm one makes the last bit worth it |
| release $`O`$ | open the gripper, half of it for the command itself | opening takes several steps. The command pays at once, before the fingers have moved |
| placed $`P`$ | everything right at the same time | this is the real goal. The other terms only lead the way |
| open/close cost | don't be too sure about "closed" | far from the switching point random actions never open the gripper. It comes late, otherwise it doesn't learn to grasp |

**Check of the stages** (pay per step, ideal case):

| stage | pays |
|---|---|
| closed around the beaker on the table | 5.5 |
| held 5 cm over the spot | 58.5 |
| standing on the spot, gripper closed | 85.5 |
| gripper open, placed | 133.5 |

That is why lowering has the largest weight (45): going down the last 5 cm has to pay clearly more than hovering, here 27 per step.

More about the parts they all share: [how the rewards work](../isaaclab_ur7e/README.md#how-the-rewards-work).

### What went wrong on the way

Placing was much harder than lifting. Each of these cost me at least one training run
(videos in the [training notes](../isaaclab_ur7e/TRAINING_NOTES.md)):

- **Hovering.** The policy held the beaker a few cm over the spot, because going down lost the
  lift reward. Now the lift reward stays over the spot and lowering pays at every height.
- **Sliding.** One policy pushed the beaker over the table to the spot. That looked like success,
  so now the beaker has to be at least 4 cm up at some point.
- **Not letting go.** Opening the gripper takes several steps in a row, and random actions almost
  never got there. Rewarding the open command itself fixed that, together with keeping the
  open/close action near its switching point. With the strong version of that penalty from the
  start it didn't learn to grasp, so it comes later.
- **Simulation glitches.** Pressing into the table sometimes threw one robot around at huge speed.
  The squared joint velocity penalty then ruined the value function, and success dropped again
  after a good start (22 % in that run). With the joint speed capped in the reward and the
  observation, training stayed stable.

## Run

From the repo root, after installing [isaaclab_ur7e](../isaaclab_ur7e). With a newer NVIDIA
driver add `--kit_args=--/app/vulkan=false`, see there.

```
python isaaclab_ur7e/scripts/train.py --task UR7e-Beaker-PickPlace-v0 --headless --num_envs 4096
python isaaclab_ur7e/scripts/play.py --task UR7e-Beaker-PickPlace-Play-v0 --video --video_length 500
python isaaclab_ur7e/scripts/evaluate.py --task UR7e-Beaker-PickPlace-v0 --checkpoint logs/rsl_rl/ur7e_beaker_pick_place/<run>/model_2499.pt --headless
python isaaclab_ur7e/scripts/plot_tb.py logs/rsl_rl/ur7e_beaker_pick_place/<run> --tags Train/mean_reward Episode_Reward/lowered Episode_Reward/placed --out ur7e-pick-place-isaaclab/media/training.png
```

## Results

| | |
|---|---|
| GPU / num_envs | RTX 4060 Ti (8 GB) / 4096 |
| training time | 59 min (2500 iterations, one seed) |
| place success, 1000 episodes | 98.6 % |
| distance to the spot at the end | median 6.9 mm, 90 % below 9.8 mm |
| beaker tipped over | 0.0 % |

The policy was trained before a small gripper model fix and tested again after it, see the
[training notes](../isaaclab_ur7e/TRAINING_NOTES.md).

![training](media/training.png)

## Limitations

- The policy is fast: the beaker is on the spot after about half a second. A real robot would
  need a speed limit in the reward or the controller.
- It lifts the beaker only as high as needed, so it would not clear obstacles.
- After letting go the open gripper stays around the beaker, it doesn't move back.
