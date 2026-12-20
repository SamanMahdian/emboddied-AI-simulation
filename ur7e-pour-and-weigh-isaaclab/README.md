# Pour and weigh: the robot checks its own work (UR7e, Isaac Lab)

Follow-up to the [pouring](../ur7e-pouring-isaaclab). The robot gets an amount, here 100 g. It finds two beakers and a lab balance with a ZED 2i
camera in front of the table, puts the empty beaker on the balance, reads the display with its wrist camera, pours from a second beaker, puts that one back on the table, reads the display again and compares.
It only reports the result, it doesn't correct anything.
Task code: [isaaclab_ur7e](../isaaclab_ur7e) (`UR7e-Weigh-*-v0`).

![views](media/views.gif)

One run, 3x speed. Left: front view. Right: the last ZED 2i picture with the points that the network found (the positions are in cm), what
the wrist camera sees, and a close view of the balance (only for you, the robot doesn't use it).
The bar shows which part does the step: a trained policy, a policy that learned from a script, or a script.

**At a glance**

| | |
|---|---|
| Goal | 100 g +- 10 g (10 beads of 10 g) in the beaker on the balance, measured by the robot itself |
| Method | five small policies (PPO, the pouring learned from a script with DAgger), connected by a behavior tree |
| Finding the objects | a keypoint network that I trained on 3000 simulator pictures, 0.6 mm off in the simulator (median, beakers) |
| Reading the display | [PARSeq](https://github.com/baudm/parseq), an open source text model, without extra training |
| Stack | Isaac Lab 2.3.2, rsl_rl PPO |
| Result | 73 % of 400 runs finish with 100 g +- 10 g, 64 % also without losing a bead (with exact positions 75 % and 66 %). With real camera pictures: 12 of 20 runs, display read right 70 of 70 times |

## What is a policy and what is a script?

| step | who does it |
|---|---|
| before every movement and before reading: find the beakers and the balance | trained network, see [below](#how-the-robot-finds-the-beakers) |
| a beaker in the gripper | calculated from the arm pose, a script |
| 1. put the empty beaker on the balance | trained policy (PPO, started from my [side grasp](../ur7e-side-grasp-isaaclab) policy) |
| 2. look at the display | trained policy (PPO from zero) |
| 3. read the number | open source model (PARSeq). Where the display is in the picture is calculated from the arm pose and the balance position |
| 4. move to the start pose for pouring | trained policy (PPO from zero) |
| 5. pour 100 g | **policy that learned from a script** (DAgger), see below |
| 6. put the other beaker back on the table | trained policy (PPO from zero) |
| 7. look and read again | same as 2 and 3 |
| 8. subtract and compare | script |
| order of the steps, when a step is done, second try for looking | behavior tree, a script ([behavior_tree.py](../isaaclab_ur7e/ur7e_tasks/behavior_tree.py)) |

The behavior tree never moves the arm. The joint action has a speed limit of 0.25 m/s at the gripper, like the limits in a real robot controller.

## How the robot finds the beakers

Only the left lens of the ZED 2i, one colour picture before every movement and before reading the display. No depth, because real depth cameras often fail on glass.

1. **Pictures.** The simulator made 3000 pictures with labels ([make_pictures.py](../isaaclab_ur7e/scripts/make_pictures.py)). The arm stands where
   the single steps really end, the objects are up to 3 cm outside their usual areas, and the light changes.
2. **Network.** Keypoint R-CNN from torchvision, started from its COCO weights and trained for 50 minutes. It marks four points per object: the bottom and
   the rim of a beaker, the corners of the balance.
3. **From pixels to the table.** The robot knows how high each point is, because everything stands on the table or on the plate. With the camera position $`c`$
   and the direction $`d`$ of the pixel, the point is where the ray reaches this height $`h`$:

```math
p = c + \frac{h - c_z}{d_z}\,d
```

4. **Which beaker is which?** The network doesn't know. At the start it is the one next to the middle of its start area, later the one next to where it was last.
5. **In the gripper** a beaker is not searched. It moves with the arm. The closing fingers push it about 1 to 2 cm forward. I measured that once
   and added it as a fixed number, the rest is about 5 mm off (median).

![detector](media/detector.jpg)

Six of the 400 test pictures. Red: beaker, green: balance.

| on 400 other pictures | found | error, median | 95 % below | largest |
|---|---|---|---|---|
| beaker on the table | 513 of 513 | 0.6 mm | 1.4 mm | 2.4 mm |
| beaker on the balance | 281 of 281 | 0.6 mm | 1.4 mm | 3.1 mm |
| balance | 399 of 400 | 0.5 mm, 0.12 deg | 1.0 mm, 0.37 deg | 3.4 mm |

These numbers are for the simulator. There the camera position and the lens are known exactly, and the pictures look like the training pictures. A real camera
will be worse.

**How exact does it have to be?** Before the training I gave the robot wrong positions on purpose, 100 runs each:

| every position wrong by | 0 mm | 5 mm | 10 mm | 20 mm |
|---|---|---|---|---|
| balance also turned by | 0 deg | 1 deg | 2 deg | 4 deg |
| runs within 10 g | 74 | 74 | 71 | 30 |

So about 1 cm is fine. The policies never trained with wrong positions, and they are the same as before I added the detector.

The robot also takes a new picture right before it reads the display, because the arm often pushes the balance on its way there (see [limitations](#limitations)).

## The balance

Modeled after the KERN EMB 500-1: 170 x 244 x 39 mm, 150 mm plate, 500 g in steps of 0.1 g. The datasheet has no drawing, so the exact place of
plate and display and the tilt of the display are my estimate ([balance.py](../isaaclab_ur7e/ur7e_tasks/balance.py)).

- The balance shows the **mass of everything that stands on it**, after a filter that needs about 3 s to settle like a real one. The contact sensor tells what
  stands on the plate. So this balance is perfect, a real one isn't. My first version used the contact force, see [what went wrong](#what-went-wrong-first).
- The display has 7 bars per digit that switch on and off. The camera sees a picture of it, nobody tells the robot the number.

## How the pouring was learned

My old pouring policy pours into a beaker on the table. On the balance everything is 39 mm higher. More PPO training on top of it made it worse: the
beaker leaned back and the beads landed 7 cm beside the other one, with 42 % of the tries within one bead.

So I used the old policy as a teacher with three tricks ([teach_pour_higher.py](../isaaclab_ur7e/scripts/teach_pour_higher.py)):

1. As soon as the beaker is lifted, everything the old policy sees is shifted down by up to 39 mm. It thinks it pours on the table.
2. Its joint targets are shifted up again by the same amount, with the Jacobian $`J`$ of the arm: $`\Delta q = J^T (J J^T + \epsilon I)^{-1} \Delta x`$.
3. Over the other beaker a simple rule moves the lip back to the place where the old policy pours best.

The new policy sees the real values and learns the actions of the teacher, also in situations that it got into itself:

```math
\min_\theta\ \mathbb{E}\big[\,w\,\lVert \pi_\theta(o) - a_{teacher} \rVert^2\,\big]
```

The teacher is within 10 g in 87 % of 400 tries, the new policy in 83 % of 1000.

## Rewards

The first and the last step use the rewards of the [side grasp](../ur7e-side-grasp-isaaclab#reward), with the plate or the table spot as goal. These terms are new.

**Put the beaker on the balance**

```math
r = r_{side\ grasp} + 50\,P\,\min\big(1,\tfrac{d}{0.15}\big) - 20\,Z - 200\,\Delta_{balance}
```

| part | in plain words | why |
|---|---|---|
| $`P\,\min(1, d/0.15)`$ | after the beaker stands ($`P`$), move the open gripper $`d`$ = 15 cm away | the next step starts here. Before, the arm started with the gripper around the beaker and knocked it over |
| $`Z`$ | beaker already low but not over the plate yet | on the table it may slide the last centimetres. Here it pushed the balance away. With -60 falling over became the better deal, so -20 |
| $`\Delta_{balance}`$ | how far the balance moved, m | -2 for 1 cm |

**Look at the display** ($`p`$ = distance of the lens to the goal, 24 cm before the display, $`\varphi`$ = angle to the goal)

```math
\begin{aligned} r = {} & 2\big(1-\tanh\tfrac{p}{0.3}\big) + 4\big(1-\tanh\tfrac{p}{0.05}\big) + \big(1-\tanh\tfrac{p}{0.2}\big)\Big[12\,\max\big(0,1-\tfrac{\varphi}{2}\big) + 4\big(1-\tanh\tfrac{\varphi}{0.5}\big)\Big] \\ & + 4\big(1-\tanh\tfrac{p}{0.1}\big)\big(1-\tanh\tfrac{\varphi}{0.1}\big) + 10\,S - 200\,(\Delta_1+\Delta_2) \end{aligned}
```

| part | in plain words | why |
|---|---|---|
| two distance terms | a long pull and a precise one | the arm starts far away, but the goal is only a few centimetres wide |
| $`12\,(1-\varphi/2)`$ | the same pay for every degree | with tanh alone the reward was flat far away. The camera was at the right place and stayed turned the wrong way |
| angle terms times distance | turning counts more the closer it is | first go there, then aim |
| $`S`$ | 1 when the display is in view | the real goal: within 4 cm and 9 deg, slower than 6 cm/s |
| $`\Delta_1, \Delta_2`$ | how far the beakers were pushed, m | don't touch anything |

**Move to the pouring pose** ($`j`$ = largest difference of a joint, rad): $`r = 2(1-\tanh j) + 4(1-\tanh\tfrac{j}{0.1}) + 6\,[\,j<0.06\,]`$, minus the same pushing terms.

**Put the other beaker back**

```math
r = r_{side\ grasp} + 50\,P\,\min\big(1,\tfrac{d}{0.15}\big) - 40\,G\,\mathrm{clip}(0.3 - a_g,\,0,\,1) - 100\,H\,\mathrm{clip}(a_g + 0.5,\,0,\,1) - 60\,N - 200\,\Delta_{other}
```

| part | in plain words | why |
|---|---|---|
| $`N`$ | beaker too low while it is still next to the other one | after pouring it hangs 4 cm above the other rim, and the first version dropped right into it |
| $`G\,(0.3-a_g)`$ | beaker stands on its spot ($`G`$), but the gripper action $`a_g`$ is not clearly open | the reward for letting go only starts at $`a_g = 0`$. At -0.4 the policy never found it. This term shows the direction |
| $`H\,(a_g+0.5)`$ | beaker in the air ($`H`$), but the gripper action is not clearly closed | in the first steps the gripper opened a bit and the beaker slipped out. If it opens in the air ($`a_g > 0`$), the episode also ends |

## Results

**The whole task.** 400 runs with random positions, seeds 21 and 22 in both columns, the same policies. No pictures here, because 200 environments with cameras don't fit on my
GPU. Instead the robot gets every position with a random error from the list of errors that I measured on the 400 test pictures. The weight comes
from the number of beads in the beaker.

| | positions with the detector error | exact positions from the simulator |
|---|---|---|
| finished all steps | 330 of 400 (82.5 %) | 322 of 400 (80.5 %) |
| finished and within 10 g | 291 (**73 %**) | 300 (75 %) |
| the same, and no bead lost | 257 (64 %) | 263 (66 %) |

The detector costs almost nothing, 9 of 400 runs is less than the normal variation between two tests. So I didn't train the policies again.

Where the other 70 runs stopped with the detector error: pouring 37, beaker on the balance 16, looking 8, beaker back 5, start pose 4. Pouring is the weak step: in 27 of
these 37 runs something falls over, the others take too long.

Beads in the beaker in the 330 finished runs: 9 beads 81 times, 10 beads 142, 11 beads 68, 12 or more 39.

**With the cameras.** 20 more runs, one after the other, where the robot finds everything in the ZED 2i picture and reads the display with the wrist camera (seed 62).
15 finished, 12 of them within 10 g and without a lost bead, the other 3 had 12 beads. Four runs stopped while pouring and one while putting the beaker back.
The detector found every object in every picture (482 of 482), 0.8 to 0.9 mm off in the median and 15.5 mm at worst. PARSeq read the display right 70 of 70 times. The median run
takes 35 s in the simulation.

Before the detector, with exact positions, it was 17 of 20 (seed 41). 20 runs are too few to compare 12 and 17, so the big test is the better number.

The raw results are in [results](results).

**Each step alone**, 1000 episodes each. The start states are the end states of the step before.

| step | success | counts as success |
|---|---|---|
| beaker on the balance | 97.5 % | upright on the plate, within 3 cm, gripper away |
| look at the display | 99.1 % | camera within 4 cm and 9 deg, slower than 6 cm/s |
| start pose for pouring | 100 % | |
| pour | 83 % | 9 to 11 beads in the other beaker. With no bead lost and the beaker upright again: 73 % |
| other beaker back | 99.0 % | upright on the table, within 4 cm of its spot, gripper away |

Multiplied, the steps give about 79 %. The whole task is close to that with 73 %. Without a lost bead it is 64 %, the first version of the chain had 11 % there, see below.

## What went wrong first

- **Good steps, bad chain.** Every step worked alone, but the first complete chain only finished within 10 g and clean in 11 % of the runs. The handovers were the problem:
  each policy started in a situation that it didn't know. Now each step trains from the real end states of the step before, also with an arm that still moves a bit.
- **The beaker slipped at the handover.** The policy for putting it back opened the gripper for two steps, about 0.1 s, and the beaker fell in about 10 % of the runs.
  A penalty alone didn't help, because the variation of the gripper action had shrunk to 0.008 and PPO had nothing to choose from. I set it back
  to 0.15 and let the episode end when the gripper opens in the air. After 90 iterations it went from 72 % to 1 % of the training episodes.
- **The gripper never let go.** The policy put the beaker down perfectly and then held it for the rest of the time. The variation of its gripper action had
  shrunk to 0.05, so it never tried to open. More variation and the penalty above fixed it.
- **The second look failed.** It worked in 99 % of the tries after step 1, but almost never after step 6, because the arm starts somewhere else there.
  Now it trains with the real end poses of both steps.
- **The balance was wrong.** At first the weight was the contact force on the plate. Empty beakers were fine, but with beads the simulator reported forces that were
  up to 23 g off (85 runs, median 3.4 g). In the first 20 runs with camera the robot rejected 5 of 14 good results because of this. More solver
  iterations didn't help and changed the pouring. Now the balance adds up the masses.
- **The camera looked at the wrong part of the picture.** The simulator gave me the camera pose from the start of the episode. Now I calculate it from the arm pose.
- **The exact position hid a problem.** At first the robot still used the balance position from the simulator to cut the display out of the picture. With the position
  from the detector it read the display right only 70 of 269 times. The detector was fine, but the arm pushes the balance on the way to the display, 19 mm in the median of
  95 runs. A new picture right before reading solved it.
- **The grasp came too late.** To know when a beaker is in the gripper, my first version waited until the fingers stood still. By then the arm was already lifting, and only 3 of 100
  runs worked, even with exact positions. Now it counts as grasped when the fingers reach the width of the beaker.
- **Cylinders instead of beakers.** Placing trained with a closed cylinder because it is faster to simulate: 94.3 %. With the hollow beaker it was 90.7 %, so it got
  extra training with the real shape.

## Run

From the repo root, after installing [isaaclab_ur7e](../isaaclab_ur7e). With a newer NVIDIA driver add `--kit_args=--/app/vulkan=false`, see there.

```
python -m pip install --no-deps timm
python isaaclab_ur7e/scripts/get_parseq.py
python isaaclab_ur7e/scripts/weigh_run.py --runs 100 --errors policies/zed_detector_errors.csv --out videos/weigh --headless
python isaaclab_ur7e/scripts/weigh_run.py --camera --detector --runs 10 --video --out videos/weigh --headless
```

The first run command has no cameras, takes the positions with the measured error and the weight from the beads in the beaker. It is only for testing the movements. The second
one finds the objects and reads the display with the cameras. Without `--errors` and `--detector` the positions are exact.

**Training the detector.** The pictures start from the end states that `weigh_eval.py` saves, see below.

```
python isaaclab_ur7e/scripts/make_pictures.py --count 3000 --seed 1 --out data/zed --headless
python isaaclab_ur7e/scripts/make_pictures.py --count 400 --seed 2 --out data/zed_test --headless
python isaaclab_ur7e/scripts/train_detector.py --data data/zed --test data/zed_test --out policies/zed_detector.pt --errors policies/zed_detector_errors.csv --headless
```

**Training.** Each step needs the end states of the step before, `weigh_eval.py` saves them:

```
python isaaclab_ur7e/scripts/transfer_to_weighing.py place policies/ur7e_side_grasp.pt logs/start_weigh_place.pt
python isaaclab_ur7e/scripts/train.py --task UR7e-Weigh-Place-v0 --init_from logs/start_weigh_place.pt --critic_first 5 --headless
python isaaclab_ur7e/scripts/weigh_eval.py --task UR7e-Weigh-Place-v0 --checkpoint <model.pt> --save logs/weigh_after_place.pt --headless
```

Then the same with `Look`, `Ready` and `Return` (`transfer_to_weighing.py return` makes the start network for the last one, `Look` and `Ready` start from zero). The pouring is taught and not trained with PPO:

```
python isaaclab_ur7e/scripts/transfer_to_weighing.py pour policies/ur7e_pouring.pt logs/start_weigh_pour.pt
python isaaclab_ur7e/scripts/teach_pour_higher.py --teacher policies/ur7e_pouring.pt --student logs/start_weigh_pour.pt --gain 2 --save logs/pour_taught.pt --headless
```

`Look` also needs `logs/weigh_after_return.pt`. For the first training remove that file from the list in `weigh_env_cfg.py`, and add it again later.

## Limitations

- Beads are not a liquid. One bead is 10 g, so the amount only comes in steps of 10 g.
- The detector only knows pictures from this simulator, with this camera position and these two beakers. It needs real pictures before it can work on a real table.
- The pouring policy gets the number of beads in each beaker from the simulation, and uses that to stop. So the balance checks the result, but it doesn't control
  the pouring. The check that the pouring is finished uses the same number.
- The simulation also tells the behavior tree when something fell over.
- How a beaker sits in the gripper is measured for this beaker and this grasp.
- I loosened some limits during the project: beaker on the plate within 3 cm (first 2 cm), back on the table within 4 cm (first 2 cm), camera within
  4 cm and 9 deg at up to 6 cm/s (first 3 cm, 6 deg, 2 cm/s). The goal of 100 g +- 10 g did not change.
- Each policy comes from several training runs in a row with changed rewards. I haven't repeated the training from zero or with another seed.
- The first look at the display still pushes the balance by about 2 cm. Its reward only counts pushing the beakers. A real lab balance shouldn't be pushed, so this needs a new training.
- Only simulation, never tested on a real robot.
