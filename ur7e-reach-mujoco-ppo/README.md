# UR7e reach with PPO (MuJoCo + Stable-Baselines3)

The simplest RL task for the arm: move the gripper TCP to a random point
above the table and keep the tool pointing down. Same task as
[ur7e-reach-isaaclab](../ur7e-reach-isaaclab), but on CPU with one
MuJoCo env per process, to see how the two setups compare.

![reach](media/reach.gif)

## Setup

| | |
|---|---|
| robot | UR7e + 2F-140 from [ur7e-mujoco-scene](../ur7e-mujoco-scene) |
| observation (21) | joint angles (rel. to home), joint velocities, TCP xyz, goal xyz, goal - TCP |
| action (6) | joint target change, max 0.05 rad per step |
| control | 20 Hz, 100 steps (5 s) per episode |
| goal range | x 0.30-0.65 m, y -0.30-0.30 m, z 0.10-0.40 m |
| reward | -distance - 0.1 * tool tilt - 0.01 * action^2, +0.5 when within 2 cm |
| algorithm | SB3 PPO, MLP 128x128, 4 envs, 1M steps |

## Run

```
pip install -r requirements.txt
python train.py --steps 1000000 --envs 4
python evaluate.py runs/ppo_seed0/policy.zip
python plot_training.py runs/ppo_seed0
```

## Results (seed 0)

![training](media/training.png)

Evaluated on 100 new goals (seeds the policy never saw in training):

| metric | value |
|---|---|
| success (< 2 cm at the end) | 100 % |
| final distance, median | 2.9 mm |
| final distance, 90th percentile | 4.7 mm |
| tool tilt at the end | 1.3 deg |
| time to first reach the goal, median | 0.45 s |

Success went over 90 % after about 200k steps. Training 1M steps took about
22 min on a 4-core CPU.

## Design choices
- The reward has a small tool tilt term. Distance alone doesn't care how the
  gripper is oriented, and a tilted gripper is useless for grasping later.
- Actions are joint *changes* (like jogging), not absolute joint targets, so
  a random early policy can't make the arm jump.
- Episodes don't end on success, so the policy also has to stay at the goal.

## Ideas to try
- train without the tilt term and compare the final tool angle
- compare with the Isaac Lab version on wall-clock time to 90 % success
