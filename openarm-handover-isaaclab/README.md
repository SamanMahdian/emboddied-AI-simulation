# Handing a test tube from one arm to the other (OpenArm, Isaac Lab)

A two-arm robot moves a 15 ml tube between two racks that only one arm each can reach. The left arm takes the tube out of
its rack by the cap and holds it up in the middle, the right arm takes it by the body, the left one lets go, and the right
arm puts it into a given hole of the other rack. Same tube and racks as the [Panda project](../panda-tube-rack-isaaclab).
Task code: [isaaclab_ur7e/lab_tasks](../isaaclab_ur7e/lab_tasks) (`OpenArm-Handover-v0`).

![handover](media/handover.gif)

**At a glance**

| | |
|---|---|
| Robot | OpenArm, two 7-joint arms with parallel grippers (Isaac Lab asset) |
| Goal | tube all the way down in the right hole of the other rack, both grippers open |
| Method | a scripted teacher, and a policy that learns to copy it while it acts itself (DAgger) |
| Stack | Isaac Lab 2.3.2, rsl_rl network, 1024 envs |
| Result | 100 % success in two tests with 1000 episodes each, the arms stay at least 10.5 mm apart |

## Task

- **Action (8):** speed of each gripper in x, y, z (max 0.2 m/s, 1 m/s²) and open/close for each gripper. Each gripper keeps a fixed
  direction, the controller ([actions.py](../isaaclab_ur7e/lab_tasks/actions.py)) solves the inverse kinematics per arm.
- **Grips:** the left gripper takes the cap from above (75 deg down), the right one takes the body further down (30 deg down).
- **Observations (48):** both grippers, their speeds and finger openings, tube from each grasp point, tube axis, tube from the handover point
  and from the goal hole, some of them magnified for the last 3 cm, last action.
- **Random every time:** rack positions (+-2.5 cm), start and goal hole.

## Reward, and why the final policy doesn't use it

I did write a reward for this task (`OpenArm-Handover-Train-v0`). With it PPO never learned to grasp, so the final policy learns from a script. Both are explained here.

### The reward I tried

The same idea as for the [Panda tube](../panda-tube-rack-isaaclab#reward), with twice as many stages. $`H = 1`$ once the right hand alone has held the tube in the air.

```math
r = 12\,L + \sum_{i\ \text{before}} w_i\,\big[H + (1-H)\,f_i\big] + \sum_{j\ \text{after}} w_j\,H\,f_j - r_{cost}
```

$`L`$ is the lift factor of the tube, "before" and "after" mean the stages before and after the handover.

**Why $`H`$ is in these terms.** After the handover the left hand is empty and the tube moves away from the meeting point. Without $`H`$ the robot would lose all rewards of the first half
just by going on. With it, every stage that is done stays paid.

| stage | weight | $`f`$ in plain words |
|---|---|---|
| left hand to the cap, $`\sigma`$ = 0.15 / 0.02 m | 1 / 2 | get there |
| left hand closed | 3 | only with the cap between the fingers |
| tube out of the rack | 12 | always counts, also over the goal hole |
| to the meeting point | 15 | 60 % the same for every centimetre, 40 % for the last 3 cm |
| right hand to the tube, $`\sigma`$ = 0.15 / 0.02 m | 6 / 10 | multiplied by "tube is at the meeting point", otherwise the right hand waits at the rack |
| right hand closed | 12 | same factor |
| left hand lets go | 15 | only while the right hand holds it, half for the command. Letting go too early drops the tube |
| handed over ($`H`$) | 15 | the step that can't be undone |
| carry to the goal hole | 15 + 10 + 10 | three ranges as for the Panda |
| into the hole, right hand opens, placed | 30, 20, 30 | as for the Panda |
| hands away | 10 | left hand back to its start, right hand off the tube |
| outputs above full speed, open/close output above 1, action change | -3, -0.5, -0.02 | as for the Panda |

### Why it didn't work

The reward goes up with every stage, but PPO has to find each one by random motion first. With 8 stages in a row the chances multiply:

```math
P(\text{all}) = p_1 \cdot p_2 \cdots p_8, \qquad \text{for example } 0.1^8 = 10^{-8}
```

The 0.1 is only an example, I didn't measure it. In my three short runs (about 350 iterations) even the first stage, closing the left hand on the cap, was never learned. Longer runs or better settings might have
worked. I didn't try, because I could write a script for this task.

### What it uses instead

The policy acts, the scripted teacher $`\pi^*`$ says at every step what would have been right, and the policy $`\pi_\theta`$ learns to give the same answer (DAgger):

```math
\min_\theta\ \frac1N\sum_{n=1}^N \lVert \pi_\theta(o_n) - \pi^*(s_n)\rVert^2, \qquad \beta_0 = 0,\quad \beta_k = \min(1,\ 0.5+0.1\,k)
```

$`\beta_k`$ = share of the robots where the policy acts in round $`k`$. In the others the teacher acts, with some noise.

- **Why not only copy the teacher's own runs?** The teacher never gets into bad situations, so the policy wouldn't know how to get out of them. One small error leads to the
  next. Here it makes its own mistakes and sees the right answer to them.
- **Why no reward?** Every step has a right answer, so nothing has to be found by chance. The price is that the policy can't get better than the script.

The teacher itself is simple: each hand moves towards its next point $`g`$ with $`a = \mathrm{clip}(25\,(g - p),\,-1,\,1)`$, that is full speed until 4 cm before it, then slower.

More about the parts they all share: [how the rewards work](../isaaclab_ur7e/README.md#how-the-rewards-work).

## Results

1000 episodes, 250 envs, two seeds:

| | seed 123 | seed 7 |
|---|---|---|
| success | 100.0 % | 100.0 % |
| tube lost | 0.0 % | 0.0 % |
| distance to the middle of the hole, median | 1.3 mm | 1.3 mm |
| top speed, median | 0.18 m/s | 0.18 m/s |
| time until the tube is in and released, median | 10.1 s | 10.1 s |

Smallest gap between the two arms over 12 episodes ([handover_geometry.py](../isaaclab_ur7e/scripts/handover_geometry.py)): 10.5 mm.

The scripted teacher ([handover_teacher.py](../isaaclab_ur7e/lab_tasks/handover_teacher.py)) alone gets 98 %, and 128 of 128 in
the scripted check. The policy is a copy of it that doesn't need the rules any more. It isn't better than the script.

## What went wrong first

| what I saw | why | fix |
|---|---|---|
| with collisions between the arms on, the arms got stuck right at the start | parts of the same arm touched | collisions between the arms off |
| PPO from zero (3 short runs, about 350 iterations): the left arm never closed on the cap | the task has 8 steps in a row, the reward for the later ones never came. Starting half of the episodes in the middle of a scripted handover didn't help | scripted teacher + DAgger: 0 % after 3 rounds, 100 % after 6 |
| **policy and script at 100 %, but the hands passed through each other** | collisions between the arms were off, so nothing stopped the hands. I only saw it when I measured the gap on the meshes | new grip directions from a search over 36 x 36 pairs (room between the hands and reach of both arms) |
| fingers still touched once (0.2 mm) | the left fingers opened 44 mm to let go | left fingers open only 18 mm, that still leaves 7 mm per side when grasping the cap |

## Run

From the repo root, after installing [isaaclab_ur7e](../isaaclab_ur7e). With a newer NVIDIA driver add
`--kit_args=--/app/vulkan=false`, see there.

```
python isaaclab_ur7e/scripts/check_handover.py --headless
python isaaclab_ur7e/scripts/teach_lab.py --task OpenArm-Handover-v0 --rounds 12 --save logs/handover_taught.pt --headless
python isaaclab_ur7e/scripts/evaluate_lab.py --task OpenArm-Handover-v0 --checkpoint policies/openarm_handover.pt --headless
python isaaclab_ur7e/scripts/handover_geometry.py --checkpoint policies/openarm_handover.pt --headless
python isaaclab_ur7e/scripts/record_lab.py --task OpenArm-Handover-Play-v0 --checkpoint policies/openarm_handover.pt --steps 998 --out videos --headless
```

Teaching takes about 25 minutes on an RTX 4060 Ti. `handover_geometry.py` without `--checkpoint` repeats the search for the grip directions.

## Limitations

- Collisions between the two arms are off. The 10.5 mm come from 12 measured episodes, not from all 2000.
- The policy copies a script, with exact positions from the simulation. A camera would add errors the script never saw.
- The grip directions are fixed, the policy only moves the grippers. Racks further away than about 3 cm from where they are now are out of reach.
- Never tested on a real robot.
