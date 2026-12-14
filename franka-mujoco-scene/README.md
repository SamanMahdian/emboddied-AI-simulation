# Franka Emika Panda in MuJoCo

A MuJoCo scene with a Franka Emika Panda on the same lab table as the
[UR7e scene](../ur7e-mujoco-scene). It is the second robot for the
[task suite](../mujoco-task-suite) and the [reach PPO comparison](../reach-mujoco-ppo).
Keeping both scenes in the same layout (robot base at the origin, table top
at z = 0, same camera) means a task or policy written for one robot runs on
the other one by changing one flag.

![pick and place](media/pick_place.gif)

**At a glance**

| | |
|---|---|
| Robot model | MuJoCo Menagerie `franka_emika_panda`, unmodified copy in `assets/panda` |
| Changes | TCP site between the finger pads, gravity compensation on the 7 arm links (sag 6.7 -> 1.0 mm) |
| IK | damped least squares with a null-space pull to the home posture |
| IK check | 500 random tool-down targets: median 0.04 mm, max 0.14 mm, max 0.004° |
| Scripted pick and place | 50 mm beaker placed 1.2 mm from the target center |

## UR7e vs. Panda: what changes for the code

| | UR7e + 2F-140 | Panda + Franka Hand |
|---|---|---|
| Arm joints | 6 | 7 (one redundant DOF) |
| Gripper | linkage, 0-140 mm, one position actuator 0..0.7 | two parallel fingers, 0-80 mm, tendon actuator 0..255 (255 = open) |
| TCP site | `gripper_grip_site` | `tcp` (added, 103.4 mm below the hand flange) |
| Home pose | shoulder pan = π (base frame like the real robot) | Menagerie `home` keyframe |
| Beaker in this scene | 70 mm wide, 95 mm tall | 50 mm wide, 70 mm tall (the hand opens to 80 mm) |

The 7th joint is the main practical difference. With 7 joints and a 6D
target the IK has a one-dimensional family of solutions (the elbow can swing
without moving the tool). Plain damped least squares picks whatever is
closest to the start, so over many calls the elbow drifts. `ik.py` adds a
small null-space term that pulls the joints back toward home, which keeps the
arm posture stable during long scripted sequences.

## Files

| file | what it does |
|---|---|
| `build_model.py` | Menagerie Panda -> `models/panda.xml` (TCP site, gravcomp) |
| `models/scene.xml` | table, beaker, target spot and camera, includes the robot |
| `ik.py` | 7-joint DLS IK with null-space posture term, `tool_rotation(yaw)` |
| `check_ik.py` | accuracy check over 500 random targets |
| `render_media.py` | scripted pick and place, saves the GIF and `media/scene.png` |

## Run

```
pip install -r requirements.txt
python build_model.py          # only needed after changing assets/
python -m mujoco.viewer --mjcf=models/scene.xml
python check_ik.py
python render_media.py
```

Output from my run (Linux, Python 3.13, MuJoCo 4.1):

```
position error  median 0.042 mm, max 0.142 mm
rotation error  median 0.001 deg, max 0.004 deg
targets under 1 mm: 100.0 %
beaker placed 1.2 mm from the target center
```

## Notes

- **TCP location.** Menagerie has no TCP site. The finger bodies sit 58.4 mm
  below the hand frame and the pad collision boxes are centered about 45 mm
  further down, so the site is at 103.4 mm. I checked it by printing the pad
  positions at the home pose: the site is exactly halfway between the left and
  right pads.
- **Gravity compensation.** The real Panda runs a torque controller with gravity
  compensation, the Menagerie actuators are PD servos without it. Holding the
  home pose for 2 s, the TCP sagged 6.7 mm without gravcomp and 1.0 mm with it
  (the hand and fingers are not compensated). Same fix as on the UR7e.
- **Gripper.** I left the Menagerie tendon gripper as it is. It closes with up
  to 100 N, which holds the cubes and the beaker without slipping.

## Limitations

- Joint torque limits and PD gains are Menagerie's defaults, not identified on a real robot
- No self-collision checking in the IK; the scripted motions stay in safe regions

## Credits

- Franka Emika Panda model: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0), see `assets/panda/LICENSE`
