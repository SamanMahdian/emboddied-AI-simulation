# UR7e reach in Isaac Lab (PPO, rsl_rl)

Move the gripper TCP to random points above the table with the tool pointing
down, trained with many parallel envs on the GPU. The same task on CPU with
MuJoCo is in [reach-mujoco-ppo](../reach-mujoco-ppo).
Task code: [isaaclab_ur7e](../isaaclab_ur7e) (`UR7e-Reach-v0`).

<img src="media/reach.gif" width="60%">

**At a glance**

| | |
|---|---|
| Goal | GPU-parallel PPO reach, the Isaac Lab twin of [reach-mujoco-ppo](../reach-mujoco-ppo) |
| Stack | Isaac Lab 2.3.2, rsl_rl PPO, manager-based env (`UR7e-Reach-v0`) |
| Result | 100 % success over 1000 episodes, median error 3.8 mm, trained in 15 min on an RTX 4060 Ti |

## Setup

| | |
|---|---|
| robot | UR7e + Robotiq 2F-140 (UR5e USD, same kinematics) |
| observation | arm joint pos/vel, TCP position, goal position, last action |
| action | 6 absolute joint targets around home (scale 0.5) |
| control | 100 Hz physics, 50 Hz policy, 12 s episodes, new goal every 4 s |
| goal range | x 0.30-0.65 m, y -0.30-0.30 m, z 0.10-0.40 m |
| reward | -0.2 * distance, +0.1 * (1 - tanh(distance / 0.1)), +0.05 * pointing down, small action rate and joint velocity penalties (joint speed capped at 6 rad/s) |
| algorithm | rsl_rl PPO, MLP 64x64, 1000 iterations |

TCP = middle of the two finger pads, so the orientation of the flange frame
in the USD doesn't matter.

## Run

From the repo root, after installing [isaaclab_ur7e](../isaaclab_ur7e). With a newer NVIDIA
driver add `--kit_args=--/app/vulkan=false`, see there.

```
python isaaclab_ur7e/scripts/train.py --task UR7e-Reach-v0 --headless --num_envs 4096
python isaaclab_ur7e/scripts/play.py --task UR7e-Reach-Play-v0 --video --video_length 300
python isaaclab_ur7e/scripts/evaluate.py --task UR7e-Reach-v0 --checkpoint logs/rsl_rl/ur7e_reach/<run>/model_999.pt --headless
python isaaclab_ur7e/scripts/plot_tb.py logs/rsl_rl/ur7e_reach/<run> --tags Train/mean_reward Episode_Reward/position_error Episode_Reward/position_fine --out ur7e-reach-isaaclab/media/training.png
```

## Results

| | |
|---|---|
| GPU / num_envs | RTX 4060 Ti (8 GB) / 4096 |
| training time | 15 min (1000 iterations, one seed) |
| success (< 2 cm), 1000 episodes | 100 % |
| distance to the goal at the end | median 3.8 mm, 90 % below 6.5 mm |

![training](media/training.png)

One run before this one ended at 0 %. A few simulated robots got thrown around at huge speed,
and the gripper joints were not reset afterwards, so those robots stayed broken. Now every
reset restores the whole robot, and the joint speed is capped in the reward and the observation.
The table is from a test after a later fix of the gripper model. More on both in the
[training notes](../isaaclab_ur7e/TRAINING_NOTES.md).
