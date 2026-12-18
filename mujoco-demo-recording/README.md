# Recording beaker lift demos (UR7e, MuJoCo)

Data collection for imitation learning
([beaker-lift-imitation](../beaker-lift-imitation)). Two ways to get demos:

1. **By hand** with the keyboard (`teleop_record.py`), like teleoperating the
   real arm, just slower.
2. **Scripted expert** (`scripted_demos.py`): an IK waypoint follower with
   random speed, small grasp offsets and action noise, so the demos are not
   all identical. This is how I get a few hundred demos quickly.

![replayed demos](media/demos.gif)

**At a glance**

| | |
|---|---|
| Goal | demonstration data for imitation learning |
| Methods | keyboard teleoperation and a randomized scripted expert |
| Format | `.npz` with observations, actions and episode lengths |
| Key result | 200/200 scripted demos successful (seed 0), ~1 min to generate |
| Used by | [beaker-lift-imitation](../beaker-lift-imitation) |

## Task

The beaker starts at a random spot (x 0.35-0.60 m, y -0.20-0.25 m). Grasp it
and lift it at least 10 cm. Control is 20 Hz, 8 s per episode.

| | |
|---|---|
| observation (16) | 6 joint angles, finger angle, TCP xyz, beaker xyz, beaker - TCP |
| action (7) | 6 joint target changes [rad], gripper (0 open / 1 closed) |
| file format | `.npz` with `obs`, `act`, `lengths` (one entry per demo) |

## No reward here

The expert is a script, so nothing is learned in this project and there is no reward. A demo only has to pass a yes/no check, and only good ones are useful as examples. The
[imitation project](../beaker-lift-imitation#loss-instead-of-a-reward) explains what the policy minimises when it learns from them.

## Run

```
pip install -r requirements.txt
python scripted_demos.py --n 200 --out data/scripted_200.npz
python replay.py data/scripted_200.npz
python teleop_record.py --out data/teleop.npz
```

Teleop keys: arrows = x/y, page up/down = z, insert/delete = close/open,
enter = save demo, backspace = drop demo.

## Notes
- `replay.py` plays the recorded actions open loop from the same start. It
  works for these demos because the sim is deterministic. On a real robot
  this would drift, and that's exactly why you train a policy instead.
- Only successful demos are kept (with seed 0 the expert lifted the beaker
  200 out of 200 times).
- Data is not in git. Run the script to make it (about 1 min for 200 demos).
