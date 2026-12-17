---
license: apache-2.0
tags: [robotics, reinforcement-learning, isaac-lab, ur7e]
---

# Trained policies (UR7e + Robotiq 2F-140)

The final policies of my Isaac Lab projects, trained with PPO (rsl_rl) on my own PC. **Only tested in simulation, never on a
real robot.**

Copyright 2026 Saman Mahdian. The files in this folder are licensed under [Apache 2.0](LICENSE): you may use, change
and share them, also commercially, if you keep the license and this copyright notice. The code in the rest of the repo is
[MIT](../LICENSE) licensed.

| file | project | result in simulation, 1000 episodes | inputs | rate |
|---|---|---|---|---|
| `ur7e_reach` | [reach](../ur7e-reach-isaaclab) | 100 % success, median error 3.8 mm | 28 | 50 Hz |
| `ur7e_beaker_lift` | [beaker lift](../ur7e-beaker-lift-isaaclab) | 99.4 %, 1.1 mm from the goal | 33 | 50 Hz |
| `ur7e_beaker_lift_robust` | [robustness study](../beaker-lift-robustness) | 95.6 % with 2 cm position noise (plain policy 75.8 %) | 33 | 50 Hz |
| `ur7e_pick_place` | [pick and place](../ur7e-pick-place-isaaclab) | 98.6 %, 6.9 mm from the spot | 33 | 50 Hz |
| `ur7e_barrier` | [barrier](../ur7e-obstacle-pick-place-isaaclab) | 99.2 %, but fast (1.06 m/s) | 33 | 50 Hz |
| `ur7e_side_grasp` | [side grasp](../ur7e-side-grasp-isaaclab) | 97.5 %, 0.31 m/s | 33 | 25 Hz |
| `ur7e_pouring` | [pouring](../ur7e-pouring-isaaclab) | 79.9 % and 83.2 % in two tests, beads instead of liquid | 39 | 25 Hz |

## Use

`.pt` for this repo, e.g.

```
python isaaclab_ur7e/scripts/evaluate.py --task UR7e-Beaker-PickPlace-v0 --checkpoint policies/ur7e_pick_place.pt --headless
```

It also works as a start policy for a new training (`train.py --init_from`).

`.onnx` for everything else, without Isaac Lab. Input `obs` (1 x number of inputs), output `actions`. The
normalization is part of the model. Made with [export_policy.py](../isaaclab_ur7e/scripts/export_policy.py), which also checks that both files give
the same actions.

**Inputs**, in this order, in the frame of the robot base, m and rad:

| policy | observations |
|---|---|
| reach | 6 joint angles minus start pose, 6 joint speeds, TCP position (3), goal position and quaternion wxyz (7), last action (6) |
| all with 33 inputs | 6 joint angles minus start pose, 6 joint speeds, gripper joint (1), TCP position (3), beaker position (3), target position and quaternion (7), last action (7) |
| pouring | the same without the target, then beaker axis (3), second beaker (3), pouring lip minus second beaker (3), share of beads in each beaker (2), beads missing and in the air (2) |

**Outputs:** 6 joint targets and the gripper. Joint target = start pose + 0.5 x action (wrist_3 in the pouring: 1.0 x action).
Gripper: closed if the value is below 0, otherwise open. The start poses and the joint speed limits of the side grasp and the pouring are in
[ur7e_tasks](../isaaclab_ur7e/ur7e_tasks). A robot needs these limits too, they are not part of the network.

## Before you try this on a real robot

- The policies get exact object positions from the simulation. With 2 cm position noise the plain lift policy only succeeds in 75.8 %.
- Trained without delay, and without sensor noise except for the reach and the robust lift.
- They know nothing about people or other obstacles. Use the safety limits of the robot controller.
