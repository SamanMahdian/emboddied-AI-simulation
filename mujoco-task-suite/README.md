# Manipulation task suite: UR7e vs. Franka Panda

Five tabletop tasks in MuJoCo, solved by scripted experts, run on two
different robots with **the same task and expert code**. The question: how
much does each task depend on the robot and gripper, and how much position
error from perception can each task take before it breaks?

![UR7e tasks](media/tasks_ur7e.gif) ![Panda tasks](media/tasks_panda.gif)

![overview](media/overview.png)

*Top: UR7e + Robotiq 2F-140. Bottom: Franka Panda. Left to right: lift, push, stack, drawer, bin.*

**Highlights**

- 5,000 evaluated episodes: 2 robots x 5 tasks x 5 perception-error levels x 100 episodes, about 10 minutes on a 4-core CPU
- With perfect object positions, 9 of 10 robot/task pairs are at 100 %. The exception is the UR7e on push (90 %).
- Grasping tasks (lift, bin) hardly care about a 20 mm position error, because closing the gripper centers the object. Contact-placement tasks (stack, push, drawer) do.
- The Panda's smaller hand is better for pushing but worse at gripping a drawer handle in front of a panel, for reasons that come from the gripper geometry

## Tasks

| task | objects | expert | success check |
|---|---|---|---|
| lift | 40 mm cube, random position | top grasp, lift 17 cm | cube higher than 12 cm at the end |
| push | 50 mm cube, target 15 cm away in a random direction | closed gripper behind the cube, straight push | cube center within 25 mm of the target |
| stack | 40 mm cube and 50 mm cube, random, at least 12 cm apart | pick the small one, put it down on the big one | small cube on top, within 15 mm of center, both upright |
| drawer | cabinet with one drawer, random position | top grasp on the handle, pull 16 cm straight back | drawer open at least 12 cm |
| bin | 40 mm cube, 140 x 140 mm bin at a random spot | pick, drop from 15 cm above the bin center | cube inside the bin |

The experts only use two motion primitives, `move_to(position, yaw)` (a straight
TCP line, IK every 20 ms) and `gripper(open / half / closed)`. Everything
robot-specific is in `robots.py`: joint count, TCP site, home pose, how
"tool pointing down" is expressed in each TCP frame, and the gripper's
command values.

**Perception error.** The experts never read the true object positions, they
call `env.sense(name)`. It returns the true position plus an xy error of a
fixed size (0, 5, 10, 15 or 20 mm) in a random direction, drawn once per object
and episode. This mimics a camera-based pose estimate that is off by a
consistent amount. The bin position is treated as known (a fixture).

**Fair comparison.** Episode *i* uses random seed *i* for both robots, so both
see the same object layouts and the same error directions. The physics
settings (500 Hz, elliptic friction cone, `impratio` 10) are the same.

## No reward here

All five tasks are solved by scripts, so nothing is learned. The success checks in the table above are yes/no. To train these tasks with RL they would be the last stage of the reward, with
smaller steps before it, like in [pick and place](../ur7e-pick-place-isaaclab#reward).

## Results

Success rate in % over 100 episodes per cell:

![success vs noise](media/success_vs_noise.png)

| robot | task | 0 mm | 5 mm | 10 mm | 15 mm | 20 mm |
|---|---|---|---|---|---|---|
| UR7e | lift | 100 | 100 | 100 | 100 | 100 |
| UR7e | push | 90 | 88 | 74 | 44 | 26 |
| UR7e | stack | 100 | 100 | 68 | 35 | 17 |
| UR7e | drawer | 100 | 100 | 100 | 100 | 100 |
| UR7e | bin | 100 | 100 | 100 | 100 | 100 |
| Panda | lift | 100 | 100 | 100 | 100 | 98 |
| Panda | push | 100 | 100 | 99 | 96 | 74 |
| Panda | stack | 100 | 100 | 83 | 42 | 9 |
| Panda | drawer | 100 | 89 | 66 | 58 | 61 |
| Panda | bin | 100 | 100 | 100 | 100 | 99 |

Median episode length (simulated time): 5-9 s per task. The Panda takes
0.7-1.0 s longer on every task. My guess is that this comes from the start
pose: its TCP starts at 0.52 m height, the UR7e's at 0.28 m.

### Discussion

**Grasping is forgiving, placing is not.** Lift and bin stay at 98-100 %
up to 20 mm error. A parallel gripper that closes on a cube pulls it to the
center between the fingers, so the cube ends up in the same place in the
hand anyway. The only lift failures are on the Panda at 20 mm: its fingers
open to 80 mm, so a 40 mm cube that is 20 mm off-center is right at the edge
(20 + 20 = 40 mm half-opening). The 2F-140 opens to 140 mm and has plenty of
margin.

**Stacking gets the error twice.** Both cubes are sensed with an error, so the
relative error between them is up to twice the set value, and the tolerance is
15 mm. That fits the curve: fine at 5 mm (at most 10 mm combined), mostly broken
at 15-20 mm. Here the gripper doesn't help, so both robots behave almost the same.

**Drawer: the Panda's rear finger hits the drawer front.** To find out why, I
ran the Panda drawer task with a fixed handle error in each direction:

| handle error | Panda | UR7e |
|---|---|---|
| 15 mm toward the robot | open 148 mm, ok | open 156 mm, ok |
| 10 mm toward the robot | open 148 mm, ok | open 151 mm, ok |
| 10 mm toward the cabinet | **open 80 mm, failed** | open 160 mm, ok |
| 15 mm toward the cabinet | **open 79 mm, failed** | open 180 mm, ok |
| 15 mm sideways | open 145 mm, ok | open 141 mm, ok |

So only errors toward the cabinet break it. The handle sits 50 mm in front of
the drawer front. With the opening I use (about 60 mm), the rear finger comes
down close to the front panel and, with a centimeter of error, on top of it
instead of between the handle and the panel. I haven't worked out why the 2F-140
doesn't have the same problem at a similar opening; the finger shapes are very
different (the 2F-140 fingertips are long and curved in), so a fair comparison
would need a handle placement tuned per gripper. The plateau at about 60 % matches
this: roughly half of the random error directions point toward the cabinet.

**Push: the UR7e misses some diagonal pushes.** At 0 mm error, the 10 UR7e
failures end 25-37 mm from the target. All 10 are diagonal pushes (within 20°
of 45°, 135° or -135°), 6 of them between -150° and -128°. Diagonal directions
are about 44 % of all pushes, so that is not chance. My guess is that the cube
turns during these pushes because of the contact shape: the closed 2F-140 touches the cube with two rounded fingertips, the
closed Panda hand with a wider flat surface. I didn't test this further.

## Run

```
pip install -r requirements.txt
python run_suite.py                       # all 5,000 episodes, uses all CPU cores
python run_suite.py --episodes 20 --noise 0 --robots panda --tasks drawer
python plot_results.py
python make_media.py
```

Needs the two robot scenes in [`../ur7e-mujoco-scene`](../ur7e-mujoco-scene)
and [`../franka-mujoco-scene`](../franka-mujoco-scene). On Linux without a
display use `MUJOCO_GL=egl` for `make_media.py`.

## Files

| file | what it does |
|---|---|
| `robots.py` | the two robots: model, TCP, home pose, tool-down rotation, gripper values, IK |
| `suite_env.py` | builds each task scene with MjSpec on top of the robot scene, reset, motion primitives, `sense`, success checks |
| `experts.py` | one scripted expert per task, robot independent |
| `run_suite.py` | runs everything in parallel -> `results/suite.csv` |
| `plot_results.py` | plot and table above |
| `make_media.py` | GIFs and overview image |

## Limitations and next steps

- The experts are open loop: sense once, then execute. A closed-loop version
  (re-sense before the place or the push) is the obvious next step and would
  probably remove most of the stack and push failures.
- The perception error is a simple fixed offset; real pose estimates also
  have orientation error and noise that changes between frames.
- The drawer handle and gripper openings were set once for both robots, not tuned per gripper.
- Object masses and friction are plausible guesses, not measured.
