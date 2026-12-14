# UR7e + Robotiq 2F-140 in MuJoCo

A MuJoCo scene with a UR7e arm, a Robotiq 2F-140 gripper, a lab table and a
250 ml beaker. I use it as the base for my other UR7e projects (reach,
beaker lift, pick and place).

![pick and place](media/pick_place.gif)

**At a glance**

| | |
|---|---|
| Goal | a reusable, checked MuJoCo model of the UR7e + Robotiq 2F-140 on a lab bench |
| Sources | MuJoCo Menagerie UR5e (same DH/masses as UR7e), robosuite 2F-140 |
| Checks | forward kinematics vs. UR's DH table: 0.000 mm over 1000 random poses |
| Demo | scripted pick and place, beaker placed ~5 mm from target |
| Used by | task suite, reach PPO, scripted baseline, demo recording, imitation, pipelines comparison |

## What's in here

| file | what it does |
|---|---|
| `build_model.py` | merges the arm and gripper into `models/ur7e_2f140.xml` |
| `models/scene.xml` | table, beaker and target spot, includes the robot |
| `check_fk.py` | checks the model against UR's DH parameters |
| `ik.py` | small damped least squares IK for the gripper TCP |
| `jog.py` | move the tool with the keyboard in the MuJoCo viewer |
| `render_media.py` | scripted pick and place, saves the GIF and image above |

## Run it

```
pip install -r requirements.txt
python -m mujoco.viewer --mjcf=models/scene.xml   # just look at it
python jog.py
python check_fk.py
python render_media.py
```

Tested on Linux with Python 3.13 and MuJoCo 4.1.

## Notes

**Arm.** There is no public UR7e model, but UR lists the UR7e with the same
DH parameters and link masses as the UR5e, so I started from the UR5e in
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
Menagerie rounds a few link lengths to the millimetre (0.163 m instead of
0.1625 m for d1, etc.), which gave about 1 mm flange error. `build_model.py`
sets the exact DH values, and `check_fk.py` now shows 0.000 mm over 1000
random poses.

The real UR controller does its own gravity compensation. The menagerie
position servos don't, and the tool sagged about 1 cm, so the arm links use
MuJoCo's `gravcomp`.

**Gripper.** The 2F-140 model is from
[robosuite](https://github.com/ARISE-Initiative/robosuite). Things I had to
change:
- robosuite's XML uses radians but doesn't say so, and MuJoCo defaults to
  degrees, so after merging the finger limits were tiny. Fixed with
  `compiler.degree = False`.
- I replaced the tendon coupling and two actuators with joint equalities
  (like a URDF mimic) and one position actuator, 0 = open, 0.7 = closed.
- Collisions between the linkage parts are off, except fingertip to fingertip.
- With my first actuator gains the beaker slowly slid out of the fingers
  while holding it. A stiffer actuator plus `cone="elliptic"` and
  `impratio="10"` in the scene fixed it. Squeezing much harder made it worse:
  the beaker got pushed out of the grasp.

**Results from my run.** The scripted pick and place puts the beaker within
about 5 mm of the target, and it stays in the gripper while lifted.

## TODO
- the 2F-140 grip force is only roughly tuned, not matched to the real one
- beaker is a solid cylinder, not a hollow glass

## Credits
- UR5e model: MuJoCo Menagerie (BSD-3-Clause), `assets/ur5e/LICENSE`
- Robotiq 2F-140 model: robosuite (MIT), `assets/robotiq_2f140/LICENSE`
