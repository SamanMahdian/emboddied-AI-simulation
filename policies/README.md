---
license: apache-2.0
tags: [robotics, reinforcement-learning, isaac-lab, ur7e]
---

# Trained policies

The final policies of my Isaac Lab projects, trained with PPO (rsl_rl) on my own PC, some also with DAgger. **Only tested in simulation, never on a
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
| `ur7e_weigh_place` | [pour and weigh](../ur7e-pour-and-weigh-isaaclab), beaker on the balance | 97.5 % within 3 cm | 33 | 25 Hz |
| `ur7e_weigh_look` | [pour and weigh](../ur7e-pour-and-weigh-isaaclab), camera to the display | 99.1 % | 34 | 25 Hz |
| `ur7e_weigh_ready` | [pour and weigh](../ur7e-pour-and-weigh-isaaclab), start pose for pouring | 100 % | 34 | 25 Hz |
| `ur7e_weigh_pour` | [pour and weigh](../ur7e-pour-and-weigh-isaaclab), pouring, learned from a script (DAgger) | 83 % within 1 bead, 73 % also without losing a bead | 39 | 25 Hz |
| `ur7e_weigh_return` | [pour and weigh](../ur7e-pour-and-weigh-isaaclab), other beaker back on the table | 99.0 % within 4 cm | 33 | 25 Hz |
| `panda_tube_rack` | [test tube into a rack](../panda-tube-rack-isaaclab), Franka Panda | 99.3 % and 99.7 % in two tests | 26 | 25 Hz |
| `ridgeback_tube_transport` | [tube transport between benches](../ridgeback-tube-transport-isaaclab), Ridgeback + Panda, learned from a script (DAgger) | 100 % in two tests | 37 | 25 Hz |
| `openarm_handover` | [handover between two arms](../openarm-handover-isaaclab), OpenArm, learned from a script (DAgger) | 100 % in two tests | 48 | 25 Hz |

`zed_detector.pt` is not a policy. It finds the beakers and the balance in the picture of the ZED 2i in [pour and weigh](../ur7e-pour-and-weigh-isaaclab):
Keypoint R-CNN from torchvision, started from their COCO weights, trained on simulator pictures, 0.6 mm median error for the beakers there. The weights are stored with 8 bits, so load it with
[detector.py](../isaaclab_ur7e/ur7e_tasks/detector.py). `zed_detector_errors.csv` has its error for every object in the 400 test pictures.

`panda_tube_rack`, `openarm_handover` and `ridgeback_tube_transport` use other inputs and outputs than the UR7e policies below, see their READMEs. Test them with `evaluate_lab.py`.

## Use

`.pt` for this repo, e.g.

```
python isaaclab_ur7e/scripts/evaluate.py --task UR7e-Beaker-PickPlace-v0 --checkpoint policies/ur7e_pick_place.pt --headless
```

It also works as a start policy for a new training (`train.py --init_from`).

`.onnx` for everything else, without Isaac Lab. Input `obs` (1 x number of inputs), output `actions`. The
normalization is part of the model. Made with [export_policy.py](../isaaclab_ur7e/scripts/export_policy.py), which also checks that both files give
the same actions.

**Inputs** of the UR7e policies, in this order, in the frame of the robot base, m and rad:

| policy | observations |
|---|---|
| reach | 6 joint angles minus start pose, 6 joint speeds, TCP position (3), goal position and quaternion wxyz (7), last action (6) |
| all with 33 inputs | 6 joint angles minus start pose, 6 joint speeds, gripper joint (1), TCP position (3), beaker position (3), target position and quaternion (7), last action (7) |
| pouring | the same without the target, then beaker axis (3), second beaker (3), pouring lip minus second beaker (3), share of beads in each beaker (2), beads missing and in the air (2) |
| weigh_look, weigh_ready | 6 joint angles minus start pose, 6 joint speeds, gripper joint (1), TCP position (3), beaker on the balance (3), beaker with the beads (3), display (5), last action (7) |

**Outputs** of the UR7e policies: 6 joint targets and the gripper. Joint target = start pose + 0.5 x action (wrist_3 in the pouring and in all weigh policies: 1.0 x action).
Gripper: closed if the value is below 0, otherwise open. The start poses and the joint speed limits of the side grasp and the pouring are in
[ur7e_tasks](../isaaclab_ur7e/ur7e_tasks). A robot needs these limits too, they are not part of the network.

## Before you try this on a real robot

- The policies get exact object positions from the simulation. With 2 cm position noise the plain lift policy only succeeds in 75.8 %.
- Trained without delay, and without sensor noise except for the reach and the robust lift.
- They know nothing about people or other obstacles. Use the safety limits of the robot controller.
