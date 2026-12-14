# UR7e reach in Isaac Lab (PPO, rsl_rl)

Move the gripper TCP to random points above the table with the tool pointing
down, trained with many parallel envs on the GPU. The same task on CPU with
MuJoCo is in [reach-mujoco-ppo](../reach-mujoco-ppo).
Task code: [isaaclab_ur7e](../isaaclab_ur7e) (`UR7e-Reach-v0`).

<!-- media/reach.gif: from play.py --video -->

**At a glance**

| | |
|---|---|
| Goal | GPU-parallel PPO reach, the Isaac Lab twin of [reach-mujoco-ppo](../reach-mujoco-ppo) |
| Stack | Isaac Lab 2.3.2, rsl_rl PPO, manager-based env (`UR7e-Reach-v0`) |
| Status | code complete, not trained yet (needs an NVIDIA GPU) |

## Setup

| | |
|---|---|
| robot | UR7e + Robotiq 2F-140 (UR5e USD, same kinematics) |
| observation | arm joint pos/vel, TCP position, goal position, last action |
| action | 6 absolute joint targets around home (scale 0.5) |
| control | 100 Hz physics, 50 Hz policy, 12 s episodes, new goal every 4 s |
| goal range | x 0.30-0.65 m, y -0.30-0.30 m, z 0.10-0.40 m |
| reward | -0.2 * distance, +0.1 * (1 - tanh(distance / 0.1)), +0.05 * pointing down, small action rate and joint velocity penalties |
| algorithm | rsl_rl PPO, MLP 64x64, 1000 iterations |

TCP = middle of the two finger pads, so the orientation of the flange frame
in the USD doesn't matter.

## Run

From the repo root, after installing [isaaclab_ur7e](../isaaclab_ur7e):

```
python isaaclab_ur7e/scripts/train.py --task UR7e-Reach-v0 --headless --num_envs 512
python isaaclab_ur7e/scripts/play.py --task UR7e-Reach-Play-v0 --video --video_length 300
python isaaclab_ur7e/scripts/evaluate.py --task UR7e-Reach-v0 --checkpoint logs/rsl_rl/ur7e_reach/<run>/model_999.pt --headless
python isaaclab_ur7e/scripts/plot_tb.py logs/rsl_rl/ur7e_reach/<run> --out ur7e-reach-isaaclab/media/training.png
```

## Results

Not trained yet.

| | |
|---|---|
| GPU / num_envs | |
| training time | |
| success (< 2 cm), 1000 episodes | |
