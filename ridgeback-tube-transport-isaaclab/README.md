# Bringing a test tube from one lab bench to another (Ridgeback + Franka Panda, Isaac Lab)

A mobile robot takes a 15 ml tube out of a rack on one bench, drives 1.8 m to a second bench and puts the tube into a given
hole of the rack there. Same tube and racks as the [Panda project](../panda-tube-rack-isaaclab).
Task code: [isaaclab_ur7e/lab_tasks](../isaaclab_ur7e/lab_tasks) (`Ridgeback-Tube-Transport-v0`).

![transport](media/transport.gif)

**At a glance**

| | |
|---|---|
| Robot | Clearpath Ridgeback with a Franka Panda (Isaac Lab asset) |
| Goal | tube all the way down in the right hole on the other bench, gripper open |
| Method | a scripted teacher, and a policy that learns to copy it while it acts itself (DAgger) |
| Stack | Isaac Lab 2.3.2, rsl_rl network, 1024 envs |
| Result | 100 % success in two tests with 1000 episodes each, done after 16 s |

## Task

- **Benches:** 75 cm high, 1.8 m apart, both in front of the robot. The robot drives sideways between them.
- **Action (6):** speed of the base in x and y (max 0.4 m/s, 0.25 m/s²), speed of the gripper relative to the base in x, y, z (max 0.2 m/s),
  open/close. The gripper points down. While the base drives, the arm controller ([mobile_mdp.py](../isaaclab_ur7e/lab_tasks/mobile_mdp.py))
  keeps the gripper still relative to the base.
- **Observations (37):** base position and speed, gripper relative to the base, finger opening, tube and goal hole seen from the base,
  tube from the gripper, tube axis, goal hole from the tube, whether the tube has been lifted, last action.
- **Random every time:** start of the base (+-30 cm), rack positions (+-4 cm forward, +-15 cm sideways), start and goal hole.

## Why there is no reward here

The task is as long as the [handover](../openarm-handover-isaaclab): drive, grasp, lift, drive, insert, let go, with 6 outputs at once. After PPO got stuck there, I went straight to a scripted teacher.
I haven't tried PPO on this task. The only term in the code, "tube placed", is for the log and not used for learning.

**What the policy minimises** is the difference to the teacher $`\pi^*`$, in situations it got into itself (DAgger):

```math
\min_\theta\ \frac1N\sum_{n=1}^N \lVert \pi_\theta(o_n) - \pi^*(s_n)\rVert^2, \qquad \beta_0 = 0,\quad \beta_k = \min(1,\ 0.5+0.1\,k)
```

$`\beta_k`$ = share of the robots where the policy acts in round $`k`$. In the others the teacher acts, with some noise.

In plain words: the policy tries, the teacher says after every step what would have been right, and the policy learns from that. No reward has to be found by chance.

**What the teacher does.** The stages that a reward would have to pay for are rules here:

| part | formula | in plain words | why |
|---|---|---|---|
| base | $`v = \mathrm{sign}(e)\,\min\big(0.4,\ 0.8\sqrt{2\cdot0.25\,\lvert e\rvert},\ 4\,\lvert e\rvert\big)`$ | full speed, brake in time, slow in the last centimetres | $`\sqrt{2\,a\,e}`$ is the speed from which the base can still stop within $`e`$. The 0.8 is a reserve |
| when it may drive | gripper up, or the tube carried out of the rack | never drive with the gripper down in a rack | it would pull the rack or the tube along |
| arm | $`a = \mathrm{clip}(20\,(g-p),\,-1,\,1)`$ | full speed until 5 cm before the next point $`g`$ | fast on the way, precise at the end |
| insert | down only if $`e`$ is below 1.5 mm, then keep going while below 4 mm | first over the hole, then down | two limits, so it doesn't switch back and forth |
| let go | tube all the way down and within 8 mm | then up and away | the same check as a "placed" reward |

**Why drive and arm don't move at the same time.** The teacher waits until the base stands within 2 cm. That is slower than a person would do it, but the rules stay simple and the tube doesn't
swing into the rack. A reward for the time could teach both at once. That would need PPO on top of this policy.

More about the parts they all share: [how the rewards work](../isaaclab_ur7e/README.md#how-the-rewards-work).

## Results

1000 episodes, 250 envs, two seeds:

| | seed 123 | seed 7 |
|---|---|---|
| success | 100.0 % | 100.0 % |
| tube lost | 0.0 % | 0.0 % |
| distance to the middle of the hole, median | 1.5 mm | 1.5 mm |
| top base speed, median | 0.40 m/s | 0.40 m/s |
| time until the tube is in and released, median | 16.3 s | 16.2 s |

The scripted teacher ([mobile_teacher.py](../isaaclab_ur7e/lab_tasks/mobile_teacher.py)) gets 128 of 128 on its own. The policy
copies it, it isn't better.

## What went wrong first

| what I saw | why | fix |
|---|---|---|
| the robot floated and tipped | the robot model has no fixed root, its root link only rests on the floor | a fixed joint to the floor, so the base moves only through its three base joints |
| base stopped before the racks at the bench ends | its area ended at +-1.0 m | +-1.15 m |
| tube fell out of the gripper in 40 % of the runs, mostly right after lifting | the arm and hand gains of this robot model (800/40, hand 1e5) are stiffer and less damped than those of the Panda in my other task | the gains of the other task (400/80, hand 2e3/1e2): 128 of 128 |
| teaching crashed in the last round | all 7 million examples were kept on the GPU (8 GB) | examples in normal memory |

## Run

From the repo root, after installing [isaaclab_ur7e](../isaaclab_ur7e). With a newer NVIDIA driver add
`--kit_args=--/app/vulkan=false`, see there. The robot model is loaded from NVIDIA's asset server.

```
python isaaclab_ur7e/scripts/teach_lab.py --task Ridgeback-Tube-Transport-v0 --rounds 0 --noise 0 --save x --headless   # teacher alone
python isaaclab_ur7e/scripts/teach_lab.py --task Ridgeback-Tube-Transport-v0 --rounds 12 --save logs/mobile_taught.pt --headless
python isaaclab_ur7e/scripts/evaluate_lab.py --task Ridgeback-Tube-Transport-v0 --checkpoint policies/ridgeback_tube_transport.pt --headless
python isaaclab_ur7e/scripts/record_lab.py --task Ridgeback-Tube-Transport-Play-v0 --checkpoint policies/ridgeback_tube_transport.pt --steps 598 --out videos --headless
```

Teaching takes about 15 minutes on an RTX 4060 Ti.

## Limitations

- The base has no wheels in the simulation. It glides on three joints like a perfect holonomic base, without wheel slip or bumps.
- The robot itself has no gravity (like the Panda in my other task), so the arm never sags.
- The benches always stand at the same place and the base never turns. There is no navigation, no map and no obstacles.
- The policy copies a script, with exact positions from the simulation, no cameras.
- Never tested on a real robot.
