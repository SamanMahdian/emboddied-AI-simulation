# Scripted pick and place baseline (UR7e, MuJoCo)

Before training RL policies for the beaker tasks I wanted a simple reference:
how well does a plain IK script do? No learning here, just a fixed sequence
(above, down, close, lift, move, down, open, up) with the IK from
[ur7e-mujoco-scene](../ur7e-mujoco-scene).

![scripted pick and place](media/scripted.gif)

**At a glance**

| | |
|---|---|
| Goal | a non-learning reference for the beaker pick and place |
| Method | fixed IK waypoint sequence, open loop |
| Experiment | position error sweep 0-40 mm, 100 episodes per level |
| Key result | 99-100 % placement up to ±15 mm error, 78 % at ±20 mm, 30 % at ±40 mm |

## No reward here

This is a fixed script, nothing is learned. There is only a yes/no check at the end. The [RL version](../ur7e-pick-place-isaaclab#reward) of the same task needs a reward for every one of these
steps, because it doesn't know the order.

## Run

```
pip install -r requirements.txt
python scripted_pick.py --episodes 100
python scripted_pick.py --episodes 100 --noise-mm 20
python noise_sweep.py
```

Beaker start: random in x 0.35-0.60 m, y -0.05-0.30 m. Target spot: random
in x 0.35-0.60 m, y -0.30 to -0.10 m.
Success = lifted more than 10 cm, then placed within 2 cm of the target and
still upright.

## Results (seed 0, 100 episodes per point)

With the exact beaker position the script never fails. Placement error is
about 5 mm, mostly because the beaker shifts a little when the fingers close.

The more interesting question is what happens when the position is not exact,
like with a camera estimate. `--noise-mm` adds a uniform random error to the
x/y position the script uses:

![noise sweep](media/noise_sweep.png)

| position error | lift | place |
|---|---|---|
| 0 mm | 100 % | 100 % |
| +-10 mm | 100 % | 99 % |
| +-15 mm | 100 % | 99 % |
| +-20 mm | 82 % | 78 % |
| +-30 mm | 51 % | 49 % |
| +-40 mm | 31 % | 30 % |

So the 2F-140 forgives about 15 mm, and after that it falls off quickly. I
haven't looked at every failure yet. My guess is the fingertips land on the
beaker rim or push it away. This is
the number the learned policies should beat: a policy that uses feedback
during the grasp should handle errors that an open-loop script can't.

## Limits
- open loop: the script never looks at the beaker again after the start
- the beaker is a solid cylinder, so no slosh or glass slipping
