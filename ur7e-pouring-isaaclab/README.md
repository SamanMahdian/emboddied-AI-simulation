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
