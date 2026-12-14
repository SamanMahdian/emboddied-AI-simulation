# Beaker lift with RL (UR7e, Isaac Lab)

The main project: the UR7e with a Robotiq 2F-140 grasps a 250 ml beaker from
a random spot on the table and lifts it to a goal point in the air, without
tipping it. I worked on this kind of task during my internship. This is a
rebuild from scratch with public assets only.
Task code: [isaaclab_ur7e](../isaaclab_ur7e) (`UR7e-Beaker-Lift-v0`).

<!-- media/lift.gif: from play.py --video -->

**At a glance**

| | |
|---|---|
| Goal | grasp a 250 ml beaker and lift it to a goal without tipping |
| Stack | Isaac Lab 2.3.2, rsl_rl PPO (`UR7e-Beaker-Lift-v0`) |
| Focus | reward design for reaching, grasping, lifting and staying upright |
| Status | code complete, not trained yet (needs an NVIDIA GPU) |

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

| term | weight | why |
|---|---|---|
| TCP close to beaker, 1 - tanh(d / 0.1) | 1 | get to the beaker first |
| beaker > 4 cm up | 15 | the big step: actually lifting |
| beaker close to goal (std 0.3 m), only when lifted | 16 | carry it |
| beaker close to goal (std 0.05 m), only when lifted | 5 | be precise at the end |
| tilt, 1 - cos(angle) | -2 | a real beaker would spill |
| action rate, joint velocity | -1e-4, raised to -0.1 later | smooth motion |

The structure is the same as Isaac Lab's Franka cube lift. The goal terms
only count when the beaker is off the table, so pushing it along the table
doesn't pay. The episode ends if the beaker tips over more than 60 degrees.

## Run

```
python isaaclab_ur7e/scripts/train.py --task UR7e-Beaker-Lift-v0 --headless --num_envs 512
python isaaclab_ur7e/scripts/play.py --task UR7e-Beaker-Lift-Play-v0 --video --video_length 300
python isaaclab_ur7e/scripts/evaluate.py --task UR7e-Beaker-Lift-v0 --checkpoint logs/rsl_rl/ur7e_beaker_lift/<run>/model_1499.pt --headless
python isaaclab_ur7e/scripts/plot_tb.py logs/rsl_rl/ur7e_beaker_lift/<run> --tags Train/mean_reward Episode_Reward/lifted Episode_Reward/goal_tracking --out ur7e-beaker-lift-isaaclab/media/training.png
```

## Results

Not trained yet.

| | |
|---|---|
| GPU / num_envs | |
| training time | |
| success (lifted > 10 cm and within 3 cm of goal), 1000 episodes | |

Compare with the scripted baseline in
[ur7e-scripted-pick-baseline](../ur7e-scripted-pick-baseline).
