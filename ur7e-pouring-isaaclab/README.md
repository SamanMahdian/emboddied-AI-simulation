# Pouring 100 ml from one beaker into another (UR7e, Isaac Lab)

Follow-up to the [side grasp](../ur7e-side-grasp-isaaclab). The robot grasps a half full 500 ml beaker from the side, carries
it to an empty one, pours 100 ml and turns it upright again. Beads take the place of the liquid.
Task code: [isaaclab_ur7e](../isaaclab_ur7e) (`UR7e-Beaker-Pour-v0`).

![views](media/views.gif)

The video is played at double speed. It shows a good try. I recorded four, and in two of them beads landed on the table.

**At a glance**

| | |
|---|---|
| Goal | 100 ml +- 10 ml in the second beaker, nothing spilled, both beakers upright at the end |
| Method | PPO in stages, then the end of the pouring learned from a simple rule (DAgger) |
| Stack | Isaac Lab 2.3.2, rsl_rl PPO |
| Result | 79.9 % and 83.2 % success in two tests with 1000 episodes each, 87 % within 10 ml |

## Beads instead of liquid

A liquid simulation for more than 1000 robots at once is too much for my GPU. So the first beaker holds 25 beads with
22 mm diameter and 10 g each. They need about as much room as 250 ml, so one bead stands for 10 ml. The beakers are hollow
in the physics (16 flat walls and a floor), the glass model is only for the pictures.

With a bead friction of 0.05 nearly all of them shot out at once and flew over the second beaker. With 0.3, and the
lip 3 cm before the middle of the second beaker, a scripted test got all of them in.

## Training in stages

1. **Start from the side grasp policy** ([transfer_to_pouring.py](../isaaclab_ur7e/scripts/transfer_to_pouring.py)), so it can already grasp and carry.
2. **Without beads** (`UR7e-Beaker-Pour-Dry-v0`): carry the beaker to the empty one and tilt it. Faster, 4096 robots at once.
3. **With beads**, 1536 robots at once. With 2048 the 8 GB of the GPU were full.
4. **Learn when to turn back** ([teach_turn_back.py](../isaaclab_ur7e/scripts/teach_turn_back.py)). This is imitation learning: a simple rule
   shows the policy what to do, and the policy repeats it in situations it got into itself.

While pouring, the controller ([actions.py](../isaaclab_ur7e/ur7e_tasks/actions.py)) tilts further with at most 0.025 rad/s, about 1.5 deg
per second. Turning back is not slowed down.

## Reward

Used in stages 2 and 3. The weights are the final ones, I changed some of them between the runs.

```math
\begin{aligned} r = {} & r_{grasp} + \underbrace{15\,L + 40\,L\,\big(1-\tfrac{x}{0.6}\big) + 20\,L\,\big(1-\tanh\tfrac{x}{0.15}\big) + 10\,L\,\big(1-\tanh\tfrac{x}{0.04}\big)}_{bring\ the\ lip\ over\ the\ other\ beaker} \\ & + \underbrace{60\,T + 60\,A + 80\,B}_{pour} - 200\,\frac{n_{spilled}}{25} - r_{cost} \end{aligned}
```

$`x`$ = horizontal distance from the lip of the beaker to the pouring point, 3 cm before the middle of the other beaker. $`n`$ = beads in the other beaker, 10 is the target (100 ml).
$`r_{grasp}`$ is almost the one from the [side grasp](../ur7e-side-grasp-isaaclab#reward).

**Lift factor with a switch for the tilt.** Upright while carrying, free to tilt at the other beaker:

```math
L = \mathrm{clip}\big(\tfrac{h}{0.14},0,1\big)\; k\; \max\big(u\,v,\ \ \mathrm{clip}\big(\tfrac{0.12-x}{0.04},0,1\big)\,v'\big)
```

$`u`$ = beaker upright, $`v`$ = gripper level, $`v'`$ = gripper horizontal but free to turn around its own axis (that is the pouring), $`k`$ = 1 with the gripper at the grasp point.

**Tilt, amount, turn back** ($`\alpha`$ = pouring angle, $`\theta`$ = tilt, $`E = 1`$ from 9 beads on, otherwise 0):

```math
T = L\,\big(1-\tanh\tfrac{x}{0.08}\big)\,\max\big(\mathrm{clip}(\tfrac{\alpha}{95^\circ},0,1),\ E\big)
```

```math
A = \tfrac12\max\Big(0,\,1-\frac{|n-10|}{10}\Big) + \tfrac12\,e^{-\left(\frac{n-10}{1.5}\right)^2}
```

```math
B = E\,(0.3+0.7\,A)\,L\,\max\Big(0,\,1-\frac{\theta}{90^\circ}\Big)
```

| part | in plain words | why |
|---|---|---|
| three distance terms | the same pay for every centimetre, then more for the last 15 cm and the last 4 cm | without the middle one it stopped 20 cm before the other beaker |
| switch at $`x`$ = 8 to 12 cm | tilting is only allowed there | otherwise it pours on the way. Without the switch, tilting would lose the lift reward |
| $`k`$ | hold it at the right place | otherwise the policy scoops the beaker up |
| tilt $`T`$ | tilt further, over the beaker | beads only come out after a lot of tilting, so the way there has to pay. After 9 beads it stays paid, so turning back costs nothing |
| amount $`A`$ | right amount, not as much as possible | the wide half leads to 10 beads, the narrow peak makes the last bead matter |
| turn back $`B`$ | upright again once enough is out | same pay for every degree. With the cosine it stopped at 76 deg |
| 9 instead of 10 beads | stop a bit early | some beads are still on the way |
| spilled | -8 per bead on every step | a price for every bead on the table. Missing the target by one bead costs 14, so pouring is still worth it |

The amount reward in numbers:

| beads away from the target | 0 | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|---|
| $`A`$ | 1.00 | 0.77 | 0.49 | 0.36 | 0.25 | 0 |

**Check of the stages** (pay per step, ideal case):

| stage | pays |
|---|---|
| beaker grasped on the table | 5 |
| lip over the other beaker, still upright | 90 |
| fully tilted, nothing poured yet | 150 |
| 10 beads poured, still tilted at 76 deg | 222 |
| 10 beads poured, upright again | 290 |

**The rewards were right, and it still didn't work.** Turning back pays 68 more per step, but the policy stayed at 76 deg. The reward says what is good, it doesn't make PPO find the
way there. It would have to turn back for many steps in a row, at the right moment, by chance. So the last part is learned from a rule instead: turn upright when the beads
in the other beaker and in the air reach 9. The policy copies the rule's actions $`a^*`$:

```math
\min_\theta\ \mathbb{E}\big[\,w\,\lVert \pi_\theta(o) - a^* \rVert^2\,\big]
```

$`w`$ gives the steps while turning back and all other steps the same total weight. Otherwise the more frequent kind would dominate.

More about the parts they all share: [how the rewards work](../isaaclab_ur7e/README.md#how-the-rewards-work).

## Results

1000 episodes, 250 envs, two seeds. The policy runs without the rule:

| | seed 123 | seed 7 |
|---|---|---|
| success | 79.9 % | 83.2 % |
| poured within 10 ml / 20 ml | 86.4 % / 92.2 % | 87.3 % / 93.3 % |
| poured amount, median / mean | 100 ml / 95 ml | 100 ml / 96 ml |
| beads outside the beakers at the end | 9.4 % of the episodes | 7.3 % |
| second beaker pushed away or tipped over | 6.8 % | 5.7 % |
| first beaker tipped over | 0.2 % | 0.1 % |
| tilt of the first beaker at the end, median | 4 deg | 4 deg |
| top gripper speed, median | 0.32 m/s | 0.32 m/s |

| | |
|---|---|
| GPU | RTX 4060 Ti (8 GB) |
| training time | about 2 h without beads, 2 h 20 min with beads, 9 min for the turning back (on top of the side grasp) |

## What went wrong first

- **A fixed tilt.** After stage 3 the policy held the beaker at 76 deg and waited. That gave 100 ml on average, but only 39 % of the
  tries were within 10 ml, and it never turned the beaker upright again: 0 % success. More reward for that didn't help.
- **Too fast.** Beads keep rolling out while the beaker turns back. When I tested the rule with faster tilting (0.05 rad/s),
  it reached 40 % instead of about 80 %.
- **My test was wrong.** It first said 86.6 %. Some spilled beads weren't counted. I noticed because two beads were on the table in my first video.
- **Training on with PPO after stage 4 didn't help.** Three tries: one got worse from too much exploration noise, one
  collapsed because the learning rate was far too high, and one stayed about the same until I stopped it.

More about this in the [training notes](../isaaclab_ur7e/TRAINING_NOTES.md).

## Run

From the repo root, after installing [isaaclab_ur7e](../isaaclab_ur7e). With a newer NVIDIA driver add
`--kit_args=--/app/vulkan=false`, see there. `<side>`, `<dry>` and `<beads>` are the model files from the step before.

```
python isaaclab_ur7e/scripts/transfer_to_pouring.py <side> logs/start_pour.pt
python isaaclab_ur7e/scripts/train.py --task UR7e-Beaker-Pour-Dry-v0 --headless --num_envs 4096 --init_from logs/start_pour.pt
python isaaclab_ur7e/scripts/train.py --task UR7e-Beaker-Pour-v0 --headless --num_envs 1536 --init_from <dry>
python isaaclab_ur7e/scripts/teach_turn_back.py --checkpoint <beads> --stop 9 --creep 0.025 --num_envs 600 --save logs/pour.pt --headless
python isaaclab_ur7e/scripts/evaluate.py --task UR7e-Beaker-Pour-v0 --checkpoint logs/pour.pt --headless
python isaaclab_ur7e/scripts/record_views.py --task UR7e-Beaker-Pour-Play-v0 --checkpoint logs/pour.pt --steps 499 --out videos --headless
```

## Limitations

- Beads are not a liquid. They don't slosh, drip or run down the glass, and the amount only comes in steps of 10 ml.
- The policy knows how many beads are in each beaker. A real robot would need a scale or a camera for that.
- It gets the exact positions of both beakers from the simulation, not from the cameras.
- In about 6 % of the episodes the second beaker gets pushed or knocked over. I haven't found out yet what touches it.
- My policy comes from eight training runs in a row (five without beads, three with), and I changed rewards between them. I haven't tested the
  steps above from zero with the final settings.
- One policy, tested with two seeds. I haven't repeated the training with another seed.
