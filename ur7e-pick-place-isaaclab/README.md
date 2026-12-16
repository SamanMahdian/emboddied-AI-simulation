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

| term | weight |
|---|---|
| TCP close to beaker (std 0.1 m / 0.05 m) | 1 / 2 |
| gripper pointing down at the beaker | 0.5 |
| closing the gripper around the beaker | 2 |
| beaker height, full reward from 5 cm up or over the spot | 15 |
| beaker close to the spot in x/y (std 0.3 m / 0.1 m), only when lifted | 10 / 10 |
| lowering the beaker onto the spot | 45 |
| opening the gripper there | 20 |
| placed (success) | 30 |
| open/close action far from its switching point | -0.2, closed side -10 after 500 iterations |
| tilt | -2 |
| action rate, joint velocity (capped at 6 rad/s) | -1e-4, raised to -0.01 later |

Every stage pays more than staying in the one before. The last four stages only count
after the beaker was really lifted.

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
